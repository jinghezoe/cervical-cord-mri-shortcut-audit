"""Uniform re-segmentation of the cord (results/mri_dl_prereg_amendment3.json, exploratory).

1. segment : every analysed subject's MAVT2N4.nii is segmented with one fixed automatic T2-only command
             (Spinal Cord Toolbox `sct_deepseg spinalcord`); outputs go to results/mri_dl/reseg/.
2. cache   : the new masks are dilated and cropped exactly like the dataset masks (same crop position,
             taken from the dataset mask as in mri_dl_data.prepare), so the image inputs do not change.
3. diagnose: agreement with the dataset masks and the roughness index on both mask sets, with bootstrap CIs.

Usage: python src/mri_dl_reseg.py [segment|cache|diagnose|all]
"""
from pathlib import Path
import json, os, subprocess, sys, time
import numpy as np
import nibabel as nib
from scipy import ndimage
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from mri_dl_data import load, folder_of, crop2d, H, Y_POST, VOX_X, OFFSETS_MM, CORD_DILATE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "mri_dl"
SEG_DIR = OUT / "reseg"
CACHE = OUT / "cache" / "cord_sct.npz"
SCT_BIN = Path(os.environ.get("SCT_DIR", Path.home() / "sct_7.3")) / "bin"
BOOT, BOOT_SEED = 2000, 20261113
FAIL_DICE = 0.5


def seg_path(sid):
    return SEG_DIR / f"{sid}_seg.nii.gz"


def segment():
    _, _, _, meta = load()
    SEG_DIR.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "SCT_DIR": str(SCT_BIN.parent), "PATH": f"{SCT_BIN}:{os.environ['PATH']}"}
    log = []
    for sid, g in zip(meta.subject, meta.group):
        out = seg_path(sid)
        if out.exists():
            continue
        t0 = time.time()
        p = subprocess.run(["sct_deepseg", "spinalcord", "-i", str(folder_of(sid, g) / "MAVT2N4.nii"), "-o", str(out)],
                           cwd=SEG_DIR, env=env, capture_output=True, text=True)
        log.append({"subject": sid, "returncode": p.returncode, "seconds": round(time.time() - t0, 1)})
        print(sid, p.returncode, log[-1]["seconds"], flush=True)
        if p.returncode != 0:
            (SEG_DIR / f"{sid}_stderr.txt").write_text(p.stdout[-4000:] + "\n" + p.stderr[-4000:])
    ver = subprocess.run(["sct_version"], env=env, capture_output=True, text=True).stdout.strip()
    info_f = SEG_DIR / "run_info.json"
    info = json.loads(info_f.read_text()) if info_f.exists() else {"runs": []}
    info.update({"sct_version": ver, "command": "sct_deepseg spinalcord -i MAVT2N4.nii -o <subject>_seg.nii.gz"})
    info["runs"] += log
    info_f.write_text(json.dumps(info, indent=1))


def masks(sid, g):
    f = folder_of(sid, g)
    old = np.asarray(nib.load(f / "KMK_seg_T2space.nii").dataobj) > 0
    lab = np.rint(np.asarray(nib.load(f / "KMK_seg_T2space_labeled.nii").dataobj)).astype(int)
    im = nib.load(seg_path(sid))
    new = np.asarray(im.dataobj) > 0.5
    assert new.shape == old.shape, (sid, new.shape, old.shape)
    return old, new, lab


def cache():
    img, _, _, meta = load()
    cords = []
    for sid, g in zip(meta.subject, meta.group):
        old, new, _ = masks(sid, g)
        xs, ys, zs = np.nonzero(old)                      # crop position from the dataset mask, as before
        xc, yc = int(round(xs.mean())), int(round(ys.mean()))
        zc = int(round((zs.min() + zs.max()) / 2))
        y0, z0 = yc - Y_POST, zc - H // 2
        nd = ndimage.binary_dilation(new, iterations=CORD_DILATE)
        xi = [int(np.clip(xc + round(o / VOX_X), 0, old.shape[0] - 1)) for o in OFFSETS_MM]
        cords.append(np.stack([crop2d(nd.astype(np.float32), x, y0, z0) for x in xi]) > 0.5)
    np.savez_compressed(CACHE, cord=np.stack(cords), subject=meta.subject.to_numpy().astype(str))


def load_cord_sct(meta):
    d = np.load(CACHE, allow_pickle=False)
    assert list(d["subject"]) == list(meta.subject)
    return d["cord"]


def roughness(seg, zkeep=None, consecutive=False):
    """Median |slice-to-slice change in axial cord area| / median area.
    Primary form (consecutive=False) is the definition used in mri_dl_diagnostics.py: differences between
    successive non-empty axial slices. The restricted form uses only pairs of adjacent slices both kept."""
    area = seg.sum((0, 1)).astype(float)
    zs = np.flatnonzero(area > 0)
    if zkeep is not None:
        zs = zs[np.isin(zs, zkeep)]
    if len(zs) < 3:
        return np.nan
    a = area[zs]
    if consecutive:
        ok = np.diff(zs) == 1
        d = np.abs(np.diff(a))[ok]
        if len(d) < 2:
            return np.nan
    else:
        d = np.abs(np.diff(a))
    return float(np.median(d) / np.median(a))


def level_slices(seg, lab, levels):
    z = set()
    for L in levels:
        z |= set(np.flatnonzero((seg & (lab == L)).any(axis=(0, 1))).tolist())
    return np.array(sorted(z), int)


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else np.nan


def auc_ci(y, v, rng):
    y, v = np.asarray(y, bool), np.asarray(v, float)
    ok = ~np.isnan(v)
    y, v = y[ok], v[ok]
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    b = []
    for _ in range(BOOT):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        b.append(roc_auc_score(y[i], v[i]))
    return {"auroc": round(float(roc_auc_score(y, v)), 3),
            "ci95": [round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)],
            "n_pos": int(y.sum()), "n_neg": int((~y).sum())}


def diagnose():
    _, _, _, meta = load()
    rows = []
    for sid, g, hw, lv in zip(meta.subject, meta.group, meta.hardware, meta.hardware_levels):
        old, new, lab = masks(sid, g)
        zold = np.flatnonzero(old.any((0, 1)))
        hwz = level_slices(old, lab, sorted({L + d for L in lv for d in (-1, 0, 1)})) if hw else np.array([], int)
        keep = np.setdiff1d(zold, hwz)
        r = {"subject": sid, "group": g, "hardware": int(hw),
             "dice": dice(old, new), "volume_old": int(old.sum()), "volume_new": int(new.sum()),
             "n_slices_old": int(len(zold)), "n_slices_new": int(new.any((0, 1)).sum()),
             "dice_hardware_rows": (dice(old[:, :, hwz], new[:, :, hwz]) if len(hwz) else np.nan),
             "rough_old": roughness(old), "rough_new": roughness(new),
             "rough_old_overlap": roughness(old, zold, True), "rough_new_overlap": roughness(new, zold, True),
             "rough_old_no_hw": roughness(old, keep, True), "rough_new_no_hw": roughness(new, keep, True)}
        r["failure"] = bool(r["volume_new"] == 0 or r["dice"] < FAIL_DICE)
        rows.append(r)
    import pandas as pd
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "reseg_per_subject.csv", index=False)
    g, hw, fail = d.group.to_numpy(), d.hardware.to_numpy() == 1, d.failure.to_numpy()
    rng = np.random.default_rng(BOOT_SEED)
    metrics = ["rough_old", "rough_new", "rough_old_overlap", "rough_new_overlap", "rough_old_no_hw", "rough_new_no_hw"]
    comps = {"SCI vs Control": (np.isin(g, ["SCI", "Control"]), g == "SCI"),
             "SCI vs CSM": (np.isin(g, ["SCI", "CSM"]), g == "SCI"),
             "SCI vs CSM, hardware-positive only": (np.isin(g, ["SCI", "CSM"]) & hw, g == "SCI"),
             "CSM with vs without hardware": (g == "CSM", hw)}
    res = {"note": "exploratory (amendment 3); AUROC with SCI as positive class except the last comparison (hardware positive)",
           "failure_rule": f"empty new mask or Dice < {FAIL_DICE}",
           "failures": d[d.failure][["subject", "group", "hardware", "dice"]].round(3).to_dict("records"),
           "agreement_by_group": {}, "roughness_auroc": {}, "roughness_auroc_excluding_failures": {}, "group_median": {}}
    for grp, x in d.groupby("group"):
        res["agreement_by_group"][grp] = {
            "n": int(len(x)), "dice_median": round(float(x.dice.median()), 3),
            "dice_iqr": [round(float(x.dice.quantile(q)), 3) for q in (0.25, 0.75)],
            "dice_hardware_rows_median": (round(float(x.dice_hardware_rows.median()), 3) if x.dice_hardware_rows.notna().any() else None),
            "volume_ratio_new_over_old_median": round(float((x.volume_new / x.volume_old).median()), 3),
            "n_slices_old_median": float(x.n_slices_old.median()), "n_slices_new_median": float(x.n_slices_new.median())}
        res["group_median"][grp] = {m: round(float(x[m].median()), 4) for m in metrics}
    for name, (m, y) in comps.items():
        res["roughness_auroc"][name] = {k: auc_ci(y[m], d[k].to_numpy()[m], rng) for k in metrics}
        mm = m & ~fail
        res["roughness_auroc_excluding_failures"][name] = {k: auc_ci(y[mm], d[k].to_numpy()[mm], rng)
                                                          for k in ["rough_old", "rough_new"]}
    (OUT / "reseg_diagnostics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ["failures", "agreement_by_group"]}, indent=1))
    print(json.dumps({n: {k: v["auroc"] for k, v in c.items()} for n, c in res["roughness_auroc"].items()}, indent=1))


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("segment", "all"):
        segment()
    if step in ("cache", "all"):
        cache()
    if step in ("diagnose", "all"):
        diagnose()
