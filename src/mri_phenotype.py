"""Module 1 - level-wise normative deviation phenotype of the spinal cord on T1/T2 MRI.

For each subject and each vertebral level we measure four cord descriptors.
Healthy controls define a per-level normative range; every subject is then
described by how far each level deviates from that range (z-scores).  The
deviation map is summarised into interpretable injury-pattern descriptors
(peak deviation, affected level, number of abnormal levels).
"""
from pathlib import Path
import json, os
import numpy as np
import nibabel as nib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "mri_mendeley"
GROUPS = {"Controls": "Control", "CSM": "CSM", "SCI": "SCI"}
FEATURES = ["csa_mm2", "t2_rel", "t2_heterogeneity", "t1t2_rel"]
LEVEL_NAMES = {i: f"C{i}" for i in range(1, 8)} | {i: f"T{i-7}" for i in range(8, 20)}
MIN_VALID_FRACTION = 0.5     # a level needs >=50% artifact-free cord voxels


def load_subject(folder):
    def arr(name):
        return np.asarray(nib.load(folder / name).dataobj)
    img = nib.load(folder / "MAVT2N4.nii")
    zooms = img.header.get_zooms()
    return {
        "t2": arr("MAVT2N4.nii").astype(np.float32),
        "t1": arr("t12t2.nii").astype(np.float32),
        "seg": arr("KMK_seg_T2space.nii") > 0,
        "lab": np.rint(arr("KMK_seg_T2space_labeled.nii")).astype(int),
        "pixel_area": float(zooms[0] * zooms[1]),   # axial in-plane area (x * y)
    }


def level_features(s):
    """Return one row per vertebral level with the four cord descriptors."""
    t1, t2, seg, lab = s["t1"], s["t2"], s["seg"], s["lab"]
    valid = seg & (t1 > 0) & (t2 > 0)              # zero signal = metal artifact / no coverage
    cord_t2 = np.median(t2[valid])
    cord_ratio = np.median(t1[valid]) / cord_t2
    rows = []
    for level in sorted(set(np.unique(lab[seg])) - {0}):
        m = seg & (lab == level)
        v = m & valid
        frac = v.sum() / m.sum()
        row = {"level": int(level), "voxels": int(m.sum()), "valid_fraction": float(frac)}
        if frac < MIN_VALID_FRACTION or v.sum() < 30:
            row.update({f: np.nan for f in FEATURES})
        else:
            z = np.flatnonzero(m.any(axis=(0, 1)))
            areas = [m[:, :, k].sum() * s["pixel_area"] for k in z]
            x2 = t2[v]
            p10, p50, p90 = np.percentile(x2, [10, 50, 90])
            row.update({
                "csa_mm2": float(np.median(areas)),
                "t2_rel": float(p50 / cord_t2),
                "t2_heterogeneity": float((p90 - p10) / p50),
                "t1t2_rel": float((np.median(t1[v]) / p50) / cord_ratio),
            })
        rows.append(row)
    glob = {"cord_volume_mm3": float(seg.sum() * s["pixel_area"] * 1.25),
            "global_t2_heterogeneity": float(np.subtract(*np.percentile(t2[valid], [90, 10])) / cord_t2),
            "artifact_fraction": float(1 - valid.sum() / seg.sum())}
    return rows, glob


def extract_all(cache=ROOT / "results" / "mri_level_features.csv"):
    # MRI_FEATURE_SET=reseg reads the amendment 7 features (re-segmentation masks) instead of the dataset-mask features
    if os.environ.get("MRI_FEATURE_SET") == "reseg":
        return (pd.read_csv(ROOT / "results" / "mri_reseg_level_features.csv"),
                pd.read_csv(ROOT / "results" / "mri_reseg_global_features.csv"))
    if cache.exists():
        return pd.read_csv(cache), pd.read_csv(cache.with_name("mri_global_features.csv"))
    rows, globs = [], []
    for folder_name, group in GROUPS.items():
        for folder in sorted((DATA / folder_name).iterdir()):
            sid = f"{group}_{folder.name.split('_')[0]}"
            try:
                lv, gl = level_features(load_subject(folder))
            except Exception as e:                    # missing or broken files are logged, not repaired
                globs.append({"subject": sid, "group": group, "excluded": str(e)})
                continue
            rows += [{"subject": sid, "group": group, **r} for r in lv]
            globs.append({"subject": sid, "group": group, "excluded": "", **gl})
    lv, gl = pd.DataFrame(rows), pd.DataFrame(globs)
    cache.parent.mkdir(exist_ok=True)
    lv.to_csv(cache, index=False)
    gl.to_csv(cache.with_name("mri_global_features.csv"), index=False)
    return lv, gl


def robust_stats(x):
    x = x[~np.isnan(x)]
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med))
    return med, max(mad, 1e-6)


def normative_z(lv, min_controls=45):
    """Per-level robust z-scores against controls (leave-one-out for controls)."""
    bad = lv[lv.level > 19].subject.unique()          # vertebral label file not usable (e.g. CSM_103)
    lv = lv[~lv.subject.isin(bad)]
    out = lv.copy()
    levels = [L for L, g in lv[lv.group == "Control"].groupby("level")
              if g["csa_mm2"].notna().sum() >= min_controls]
    out = out[out.level.isin(levels)].copy()
    for f in FEATURES:
        z = np.full(len(out), np.nan)
        for i, (idx, r) in enumerate(out.iterrows()):
            ref = lv[(lv.group == "Control") & (lv.level == r.level) & (lv.subject != r.subject)][f].to_numpy()
            med, sd = robust_stats(ref)
            z[i] = (r[f] - med) / sd
        out[f + "_z"] = z
    zc = [f + "_z" for f in FEATURES]
    zz = out[zc].to_numpy()
    out["level_score"] = np.where(np.isnan(zz).all(axis=1), np.nan,
                                  np.sqrt(np.nanmean(np.where(np.isnan(zz), 0, zz) ** 2, axis=1)))
    return out, levels


def phenotype(zmap, q=0.95):
    """Summarise each subject's deviation map into injury-pattern descriptors.

    A level is abnormal when its score exceeds the 95th percentile of the
    controls' *maximum* level score, so that only ~5% of controls show any
    abnormal level (family-wise rule, fixed before looking at patients).
    """
    ctrl = zmap[zmap.group == "Control"].groupby("subject")["level_score"].max()
    threshold = float(np.quantile(ctrl, q))
    recs = []
    for sid, g in zmap.groupby("subject"):
        g = g.dropna(subset=["level_score"])
        ab = g[g.level_score > threshold]
        peak = g.loc[g.level_score.idxmax()] if len(g) else None
        recs.append({
            "subject": sid, "group": g.group.iloc[0] if len(g) else zmap[zmap.subject == sid].group.iloc[0],
            "levels_measured": len(g),
            "peak_score": float(peak.level_score) if peak is not None else np.nan,
            "peak_level": LEVEL_NAMES.get(int(peak.level)) if peak is not None else None,
            "abnormal_levels": int(len(ab)),
            "abnormal_fraction": float(len(ab) / len(g)) if len(g) else np.nan,
            "min_csa_z": float(g.csa_mm2_z.min()),
            "max_t2_rel_z": float(g.t2_rel_z.max()),
            "max_t2_het_z": float(g.t2_heterogeneity_z.max()),
            "min_t1t2_z": float(g.t1t2_rel_z.min()),
        })
    ph = pd.DataFrame(recs)
    ph["mri_pattern"] = np.select(
        [ph.abnormal_levels == 0, ph.abnormal_levels <= 2],
        ["within normal range", "focal deviation"], "extensive")
    return ph, threshold


if __name__ == "__main__":
    lv, gl = extract_all()
    zmap, levels = normative_z(lv)
    ph, thr = phenotype(zmap)
    zmap.to_csv(ROOT / "results" / "mri_deviation_map.csv", index=False)
    ph.to_csv(ROOT / "results" / "mri_phenotype.csv", index=False)
    print("levels in normative model:", [LEVEL_NAMES[L] for L in levels], "threshold", round(thr, 2))
    print(gl.groupby("group").size(), "\nexcluded:", gl[gl.excluded.fillna("").astype(str) != ""][["subject", "excluded"]].to_string())
    print(ph.groupby("group")[["peak_score", "abnormal_levels", "min_csa_z", "max_t2_het_z"]].median())
    print(pd.crosstab(ph.group, ph.mri_pattern))
