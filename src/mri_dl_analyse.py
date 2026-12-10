"""Summaries and pre-specified judgements for the convolutional network analysis (results/mri_dl_prereg.json).

Reads results/mri_dl/{oof_predictions,occlusion,gradcam}.csv and writes results/mri_dl/mri_dl_results.json.
"""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "mri_dl"
PREREG = RES / "mri_dl_prereg.json"
BOOT, BOOT_SEED = 2000, 20261113
CONDITIONS = ["original", "hardware_masked", "cord_removed", "cord_only"]
AMEND = ["hardware_masked_const", "cord_removed_const", "cord_only_const"]   # amendment 1, exploratory
AMEND2 = ["mask_only", "cord_only_hwmasked_const"]                           # amendment 2, exploratory
AMEND3 = ["mask_only_sct", "cord_only_const_sct", "cord_only_hwmasked_const_sct"]  # amendment 3, exploratory
AMEND3_PAIRS = [("mask_only", "mask_only_sct"), ("cord_only_const", "cord_only_const_sct"),
                ("cord_only_hwmasked_const", "cord_only_hwmasked_const_sct")]
TASKS = {"sci_control": "SCI vs control", "sci_csm": "SCI vs CSM"}


def ci(a):
    a = np.asarray(a, float)
    a = a[~np.isnan(a)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def boot_indices(y, rng):
    """Class-stratified subject resamples."""
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(BOOT)]


def wide_scores(pred, task, cond, subjects=None):
    d = pred[(pred.task == task) & (pred.condition == cond)]
    w = d.pivot_table(index="subject", columns="repeat", values="logit")
    y = d.groupby("subject").y.first().loc[w.index]
    if subjects is not None:
        keep = w.index.isin(subjects)
        w, y = w[keep], y[keep]
    return w, y.to_numpy()


def auc_mean(w, y, idx=None):
    if idx is None:
        idx = np.arange(len(y))
    return float(np.mean([roc_auc_score(y[idx], w.iloc[idx, r]) for r in range(w.shape[1])]))


def threshold_metrics(w, y):
    out = []
    for r in range(w.shape[1]):
        p = w.iloc[:, r].to_numpy() > 0
        sens, spec = p[y == 1].mean(), (~p[y == 0]).mean()
        out.append((sens, spec, (sens + spec) / 2))
    s, sp, ba = np.mean(out, axis=0)
    return {"sensitivity": float(s), "specificity": float(sp), "balanced_accuracy": float(ba)}


def discrimination(pred, meta, conditions=CONDITIONS, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    res = {}
    for task in TASKS:
        w0, y = wide_scores(pred, task, "original")
        idxs = boot_indices(y, rng)
        subj = w0.index
        boots, block = {}, {}
        for cond in ["original"] + [c for c in conditions if c != "original"]:
            w, yy = wide_scores(pred, task, cond)
            w = w.loc[subj]
            b = np.array([auc_mean(w, y, i) for i in idxs])
            boots[cond] = b
            block[cond] = {"auroc": auc_mean(w, y), "ci95": ci(b),
                           "auroc_per_repeat": [float(roc_auc_score(y, w.iloc[:, r])) for r in range(w.shape[1])],
                           **threshold_metrics(w, y)}
        hw = meta.set_index("subject").loc[subj, "hardware"].to_numpy()
        hb = np.array([roc_auc_score(y[i], hw[i]) for i in idxs])
        block["hardware_flag_reference"] = {"auroc": float(roc_auc_score(y, hw)), "ci95": ci(hb)}
        block["paired_contrasts"] = {f"original_minus_{c}": {"difference": block["original"]["auroc"] - block[c]["auroc"],
                                                             "ci95": ci(boots["original"] - boots[c])}
                                     for c in conditions if c != "original"}
        block["n"] = {"positive": int(y.sum()), "negative": int((1 - y).sum()), "repeats": int(w0.shape[1])}
        res[task] = block
    return res


def sensitivity(pred, meta, conditions=CONDITIONS):
    rng = np.random.default_rng(BOOT_SEED + 1)
    out = {}
    hwpos = set(meta[meta.hardware == 1].subject)
    sets = {"without_CSM_91": lambda s: s != "CSM_91", "hardware_positive_only": lambda s: s in hwpos}
    for name, f in sets.items():
        out[name] = {}
        for cond in conditions:
            w, y = wide_scores(pred, "sci_csm", cond)
            keep = [f(s) for s in w.index]
            w, y = w[keep], y[keep]
            b = [auc_mean(w, y, i) for i in boot_indices(y, rng)]
            out[name][cond] = {"auroc": auc_mean(w, y), "ci95": ci(b), "n_sci": int(y.sum()), "n_csm": int((1 - y).sum())}
    return out


def occlusion_summary(occ, meta, task, group, sign=1.0):
    """Hardware share of positive occlusion drop for hardware-positive subjects of a group.
    sign=+1: drop towards the positive class (pre-specified); sign=-1: towards the negative class."""
    d = occ[(occ.task == task)].merge(meta[["subject", "group", "hardware"]], on="subject")
    d = d[(d.group == group) & (d.hardware == 1)].copy()
    d["pos"] = np.clip(sign * d["drop"], 0, None)
    rows = []
    for (s, r), g in d.groupby(["subject", "repeat"]):
        tot = g.pos.sum()
        rows.append({"subject": s, "repeat": r, "share": g.pos[g.hardware_level == 1].sum() / tot if tot > 0 else np.nan,
                     "expected": g.hardware_level.mean()})
    per = pd.DataFrame(rows).groupby("subject")[["share", "expected"]].mean()
    per["ratio"] = per.share / per.expected
    rng = np.random.default_rng(BOOT_SEED + 2)
    b = [per.iloc[rng.integers(0, len(per), len(per))].ratio.mean() for _ in range(BOOT)]
    return {"n_subjects": int(len(per)), "observed_share": float(per.share.mean()), "expected_share": float(per.expected.mean()),
            "ratio": float(per.ratio.mean()), "ratio_ci95": ci(b),
            "per_subject": per.round(4).reset_index().to_dict("records")}


def level_profile(occ, meta):
    """Mean occlusion drop by vertebral level and group (original condition, all repeats)."""
    d = occ.merge(meta[["subject", "group"]], on="subject")
    p = d.groupby(["task", "group", "level"]).agg(mean_drop=("drop", "mean"), n=("drop", "size")).reset_index()
    p.to_csv(OUT / "occlusion_level_profile.csv", index=False)
    return p


def gradcam_summary(cam, meta):
    d = cam.merge(meta[["subject", "group"]], on="subject")
    out = {}
    for task in TASKS:
        t = d[d.task == task]
        h = t[t.hardware == 1]
        out[task] = {
            "hardware_positive": {
                "n": int(len(h)), "cam_fraction_hardware_rows": float(h.cam_hw_rows.mean()),
                "area_fraction_hardware_rows": float(h.area_hw_rows.mean()),
                "ratio": float((h.cam_hw_rows / h.area_hw_rows).mean())},
            "cord_all_subjects": {
                "n": int(len(t)), "cam_fraction_cord": float(t.cam_cord.mean()), "area_fraction_cord": float(t.area_cord.mean()),
                "ratio": float((t.cam_cord / t.area_cord).mean())},
            "cord_by_group": {g: {"cam_fraction_cord": float(x.cam_cord.mean()), "area_fraction_cord": float(x.area_cord.mean())}
                              for g, x in t.groupby("group")},
        }
    return out


def amendment(pred, meta, which=1):
    """Exploratory amendments: 1 = constant-fill repeats, 2 = mask outline only and cord only away from hardware,
    3 = the amendment 2 inputs with the cord mask from a uniform re-segmentation."""
    have = set(pred.condition)
    conds = [c for c in {1: AMEND, 2: AMEND2, 3: AMEND3}[which] if c in have]
    if not conds:
        return None
    amend = RES / f"mri_dl_prereg_amendment{which}.json"
    d = discrimination(pred, meta, ["original"] + conds, seed=BOOT_SEED)
    for t in d:
        d[t].pop("hardware_flag_reference")
    diag = OUT / "post_hoc_diagnostics.json"
    if which == 3:
        base = [a for a, b in AMEND3_PAIRS if b in conds]
        d = discrimination(pred, meta, ["original"] + base + conds, seed=BOOT_SEED)
        for t in d:
            d[t].pop("hardware_flag_reference")
        rng = np.random.default_rng(BOOT_SEED + 3)
        for t in TASKS:
            w0, y = wide_scores(pred, t, "original")
            idxs = boot_indices(y, rng)
            pc = {}
            for a, b in AMEND3_PAIRS:
                if b not in conds:
                    continue
                wa, wb = wide_scores(pred, t, a)[0].loc[w0.index], wide_scores(pred, t, b)[0].loc[w0.index]
                diff = np.array([auc_mean(wa, y, i) - auc_mean(wb, y, i) for i in idxs])
                pc[f"{a}_minus_{b}"] = {"difference": auc_mean(wa, y) - auc_mean(wb, y), "ci95": ci(diff)}
            d[t]["dataset_mask_minus_resegmented"] = pc
        rs = OUT / "reseg_diagnostics.json"
        return {"protocol": {"file": str(amend.relative_to(ROOT)), "sha256": hashlib.sha256(amend.read_bytes()).hexdigest()},
                "discrimination": d, "sensitivity_sci_csm": sensitivity(pred, meta, base + conds),
                "reseg_diagnostics": json.loads(rs.read_text()) if rs.exists() else None}
    return {"protocol": {"file": str(amend.relative_to(ROOT)), "sha256": hashlib.sha256(amend.read_bytes()).hexdigest()},
            "discrimination": d, "sensitivity_sci_csm": sensitivity(pred, meta, conds),
            "post_hoc_diagnostics": (json.loads(diag.read_text()) if diag.exists() else None) if which == 1 else None}


def judge(disc, occ_primary):
    o = disc["sci_control"]
    stop = o["original"]["auroc"] < 0.70
    h1 = o["cord_removed"]["auroc"] >= 0.80 and o["cord_removed"]["ci95"][0] > 0.60
    pc = o["paired_contrasts"]["original_minus_hardware_masked"]
    h2a = pc["difference"] >= 0.10 and pc["ci95"][0] > 0
    h2b = occ_primary["ratio_ci95"][0] > 1
    h2 = h2a or h2b
    verdict = ("consistent with reliance on hardware-related information" if h1 and h2 else
               "partial support" if h1 or h2 else "not supported")
    h3 = {"sci_control_cord_only": o["cord_only"]["ci95"][0] > 0.5,
          "sci_control_hardware_masked": o["hardware_masked"]["ci95"][0] > 0.5,
          "sci_csm_hardware_masked": disc["sci_csm"]["hardware_masked"]["ci95"][0] > 0.5}
    return {"stop_rule_triggered": bool(stop), "H1_signal_outside_cord": bool(h1),
            "H2_masking_drop": bool(h2a), "H2_occlusion_ratio": bool(h2b), "H2_hardware_dependence": bool(h2),
            "judgement": verdict if not stop else "not interpretable (stop rule)",
            "H3_residual_signal_ci_above_0.5": {k: bool(v) for k, v in h3.items()}}


def main():
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from mri_dl_data import load
    _, _, _, meta = load()
    pred_all = pd.read_csv(OUT / "oof_predictions.csv")
    pred = pred_all[pred_all.condition.isin(CONDITIONS)]
    occ = pd.read_csv(OUT / "occlusion.csv")
    cam = pd.read_csv(OUT / "gradcam.csv")
    disc = discrimination(pred, meta)
    occ_res = {
        "sci_control_SCI": occlusion_summary(occ, meta, "sci_control", "SCI"),
        "sci_csm_SCI": occlusion_summary(occ, meta, "sci_csm", "SCI"),
        "sci_csm_CSM_towards_CSM": occlusion_summary(occ, meta, "sci_csm", "CSM", sign=-1.0),
    }
    level_profile(occ, meta)
    cells = sorted((OUT / "cells").glob("*.json"))
    res = {
        "protocol": {"file": str(PREREG.relative_to(ROOT)), "sha256": hashlib.sha256(PREREG.read_bytes()).hexdigest()},
        "sample": {g: {"n": int(len(x)), "hardware_visible": int(x.hardware.sum())} for g, x in meta.groupby("group")},
        "discrimination": disc,
        "sensitivity_sci_csm": sensitivity(pred, meta),
        "occlusion": occ_res,
        "occlusion_note": "sci_csm_CSM_towards_CSM uses the drop towards the CSM class; it is a clarification added "
                          "when writing the analysis code (the protocol defines the drop towards the positive class only)",
        "gradcam_repeat1": gradcam_summary(cam, meta),
        "decision": judge(disc, occ_res["sci_control_SCI"]),
        "amendment1_exploratory": amendment(pred_all, meta, 1),
        "amendment2_exploratory": amendment(pred_all, meta, 2),
        "amendment3_exploratory": amendment(pred_all, meta, 3),
        "run": {"cells": len(cells), "device": sorted({json.loads(p.read_text())["device"] for p in cells}),
                "torch": sorted({json.loads(p.read_text())["torch"] for p in cells}),
                "total_training_minutes": round(sum(json.loads(p.read_text())["seconds"] for p in cells) / 60, 1)},
    }
    (OUT / "mri_dl_results.json").write_text(json.dumps(res, indent=1))
    for t in TASKS:
        print(t, {c: round(disc[t][c]["auroc"], 3) for c in CONDITIONS}, "flag", round(disc[t]["hardware_flag_reference"]["auroc"], 3))
    print(json.dumps(res["decision"], indent=1))


if __name__ == "__main__":
    main()
