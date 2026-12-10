"""P2 step 1 - metal instrumentation per subject and vertebral level.

Reference standard: blinded visual read (results/mri_hardware_visual_reads.csv). Sagittal T1 and T2
slabs at -22..+22 mm from the cord were shown with random codes (seed 20261019) for all 12 SCI,
all 38 CSM folders and a random 12 of 50 controls; group labels were opened only after every read
was recorded. The read was done by two radiologists blinded to group.
Controls not in the read sample are set to 0 (hardware_source = "assumed: 0/12 sampled controls").

Automated check: results/mri_hardware_auto_scores.csv (src/mri_hardware_auto_score.py) - fraction of
lateral peri-vertebral voxels dark on both T1 and T2. It did not reproduce the visual read
(metrics in the summary JSON), because air, fat and coil fall-off are as dark as metal on these
N4-corrected multi-spectral images; it is reported, not used.
"""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from mri_phenotype import load_subject, DATA, LEVEL_NAMES

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
INV = {v: k for k, v in LEVEL_NAMES.items()}
DUPLICATE_PAIR = ("SCI_90", "CSM_91")      # voxel r = 0.92, mask Dice = 0.97 after x7 intensity scaling


def level_set(s):
    if not isinstance(s, str) or "-" not in s:
        return set()
    a, b = s.split("-")
    return set(range(INV[a], INV[b] + 1))


def build():
    reads = pd.read_csv(RES / "mri_hardware_visual_reads.csv")
    lv = pd.read_csv(RES / "mri_level_features.csv")[["subject", "group", "level"]]
    rd = reads.set_index("subject")
    rows = []
    for (sid, grp), g in lv.groupby(["subject", "group"]):
        if sid in rd.index:
            r = rd.loc[sid]
            levels, src, conf = level_set(r.hardware_levels_visual), "blinded visual read", r.confidence
        else:
            levels, src, conf = set(), "assumed: 0/12 sampled controls", ""
        for L in sorted(g.level.unique()):
            near = min([abs(L - h) for h in levels], default=99)
            rows.append({"subject": sid, "group": grp, "level": int(L), "level_name": LEVEL_NAMES.get(int(L), str(L)),
                         "hardware_flag": int(L in levels), "distance_to_hardware_levels": near if levels else None,
                         "subject_has_hardware": int(bool(levels)), "hardware_source": src, "read_confidence": conf,
                         "possible_duplicate_scan": int(sid in DUPLICATE_PAIR)})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "mri_hardware_levels.csv", index=False)
    return out, reads


def summary(out, reads):
    subj = out.groupby(["subject", "group"]).subject_has_hardware.max().reset_index()
    by = {g: {"n": int(len(d)), "with_hardware": int(d.subject_has_hardware.sum())} for g, d in subj.groupby("group")}
    by["Control"]["note"] = "12 of 50 controls read (0 with hardware); remaining 38 assumed hardware-free"
    hw = out[out.hardware_flag == 1]
    auto = pd.read_csv(RES / "mri_hardware_auto_scores.csv").merge(out[["subject", "level", "hardware_flag", "hardware_source"]],
                                                                    on=["subject", "level"])
    auto = auto[auto.hardware_source == "blinded visual read"]
    sub_auto = auto.groupby("subject").agg(score=("dark_lateral_fraction", "max"), hw=("hardware_flag", "max"))
    csm = reads[reads.group == "CSM"]
    return {
        "reference_standard": "blinded visual read of sagittal T1/T2 slabs by two radiologists",
        "subjects_by_group": by,
        "CSM_with_hardware": [int(csm.hardware_visual.sum()), int(len(csm))],
        "CSM_note": "folder 13_MY has an image but no cord mask/labels and is excluded from all analyses",
        "SCI_without_visible_hardware": reads[(reads.group == "SCI") & (reads.hardware_visual == 0)][
            ["subject", "confidence", "note"]].fillna("").to_dict("records"),
        "read_confidence_counts": reads.groupby(["group", "hardware_visual", "confidence"]).size().rename("n").reset_index()
                                       .to_dict("records"),
        "hardware_levels_frequency": hw.level_name.value_counts().to_dict(),
        "possible_duplicate_scan": {"pair": list(DUPLICATE_PAIR),
                                    "evidence": "T2 voxel correlation 0.92 (median intensity ratio 7.2), cord-mask Dice 0.97; "
                                                "next-highest SCI-to-other correlation 0.73",
                                    "handling": "kept in primary analyses; sensitivity analysis drops CSM_91"},
        "automated_dark_voxel_score": {"level_auroc_vs_visual": float(roc_auc_score(auto.hardware_flag, auto.dark_lateral_fraction)),
                                       "subject_auroc_vs_visual": float(roc_auc_score(sub_auto.hw, sub_auto.score)),
                                       "conclusion": "does not discriminate; not used"},
        "interpretation": "SCI vs CSM is approximately hardware-balanced (10/12 vs 19/38 with visible hardware); "
                          "SCI vs control is fully confounded by hardware (controls 0/12 read)",
    }


def qc_figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK2, ORANGE, BLUE = "#52514e", "#eb6834", "#2a78d6"   # colours of the earlier figure style module
    reads = pd.read_csv(RES / "mri_hardware_visual_reads.csv").set_index("subject")
    picks = ["SCI_42", "SCI_102", "SCI_15", "CSM_91", "CSM_04", "Control_18"]
    folder = {"SCI": "SCI", "CSM": "CSM", "Control": "Controls"}
    fig, axs = plt.subplots(2, 6, figsize=(14, 7.6))
    for j, sid in enumerate(picks):
        g = sid.split("_")[0]
        r = reads.loc[sid]
        s = load_subject(DATA / folder[g] / r.folder)
        seg, lab = s["seg"], s["lab"]
        xs, ys, zs = np.nonzero(seg)
        cy = ys.mean(); y0, y1 = int(max(0, cy - 26)), int(min(255, cy + 26)); z0, z1 = int(zs.min()), int(zs.max()) + 1
        lvz = {int(L): np.nonzero((lab == L) & seg)[2].mean() - z0 for L in np.unique(lab[seg]) if 0 < L <= 9}
        flags = set(out[(out.subject == sid) & (out.hardware_flag == 1)].level)
        for i, off in enumerate([-14, +14]):
            x = int(np.clip(round(xs.mean() + off / 1.2), 0, s["t2"].shape[0] - 1))
            ax = axs[i, j]; ax.grid(False)
            im = s["t2"][x, y0:y1, z0:z1].T
            ax.imshow(im, origin="lower", cmap="gray", vmin=0, vmax=np.percentile(s["t2"][:, y0:y1, z0:z1], 99.5))
            for L, z in lvz.items():
                hit = L in flags
                ax.axhline(z, color=ORANGE if hit else BLUE, lw=2.5 if hit else 0.4, alpha=0.85 if hit else 0.5,
                           xmax=0.06 if not hit else 0.12)
            ax.set_yticks(list(lvz.values())); ax.set_yticklabels([LEVEL_NAMES[L] for L in lvz] if j == 0 else [], fontsize=7)
            ax.set_xticks([])
            ttl = f"{sid}\n" if i == 0 else ""
            ax.set_title(f"{ttl}T2, {off:+d} mm" + (f"\nflag: {r.hardware_levels_visual}" if i == 0 and r.hardware_visual else
                                                    ("\nno hardware" if i == 0 else "")), fontsize=8)
    fig.suptitle("Hardware QC (blinded visual read): orange ticks = levels flagged; SCI_90/CSM_91 suspected duplicate scan",
                 fontsize=9.5, x=0.01, ha="left", color=INK2)
    (RES / "figures").mkdir(exist_ok=True)
    fig.savefig(RES / "figures" / "figS_mri_hardware_qc.png", dpi=200, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    out, reads = build()
    s = summary(out, reads)
    (RES / "mri_hardware_summary.json").write_text(json.dumps(s, indent=2))
    qc_figure(out)
    print(json.dumps({k: s[k] for k in ["subjects_by_group", "CSM_with_hardware", "automated_dark_voxel_score",
                                        "hardware_levels_frequency"]}, indent=1))
