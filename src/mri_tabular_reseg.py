"""Amendment 7 (results/mri_dl_prereg_amendment7.json): level-wise tabular features in the uniform re-segmentation masks.

Steps (CLI argument):
  features  recompute the four level-wise descriptors with the amendment 3 masks
            -> results/mri_reseg_level_features.csv, results/mri_reseg_global_features.csv
  cv <set>  hardware-aware nested CV of src/mri_cv_v2.py on one feature set (ds | reseg); out-of-fold scores
            -> results/mri_tabular_reseg_oof_<set>.npz (run each set in its own process: MRI_FEATURE_SET selects it)
  analyse   reproduction check, paired contrasts, CSA-only AUROCs, prespecified rules -> results/mri_tabular_reseg.json
  all       every step in order
"""
from pathlib import Path
import hashlib, json, os, subprocess, sys
import numpy as np
import pandas as pd
import nibabel as nib

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(Path(__file__).parent))
TASKS = [("SCI", "Control", ()), ("CSM", "Control", ()), ("SCI", "CSM", ()), ("SCI", "CSM", ("CSM_91",))]
AMEND = RES / "mri_dl_prereg_amendment7.json"


def task_name(pos, neg, excl):
    return f"{pos}_vs_{neg}" + ("_without_CSM_91" if excl else "")


def slice_levels(lab):
    """Per axial slice, the most frequent non-zero dataset label, broadcast to the whole slice (0 = no label)."""
    out = np.zeros_like(lab)
    for z in range(lab.shape[2]):
        v = lab[:, :, z][lab[:, :, z] > 0]
        if v.size:
            out[:, :, z] = np.bincount(v).argmax()
    return out


def features():
    import mri_phenotype as ph
    from mri_dl_reseg import seg_path
    ds_lv = pd.read_csv(RES / "mri_level_features.csv")
    # same 99 subjects as the analysis: evaluate_mri drops subjects with invalid vertebral labels (> 19)
    keep = set(ds_lv.subject) - set(ds_lv[ds_lv.level > 19].subject)
    rows, globs = [], []
    for folder_name, group in ph.GROUPS.items():
        for folder in sorted((ph.DATA / folder_name).iterdir()):
            sid = f"{group}_{folder.name.split('_')[0]}"
            if sid not in keep:
                continue
            s = ph.load_subject(folder)
            new = np.asarray(nib.load(seg_path(sid)).dataobj) > 0.5
            assert new.shape == s["seg"].shape, sid
            lab = slice_levels(s["lab"])
            s["seg"], s["lab"] = new & (lab > 0), lab
            lv, gl = ph.level_features(s)
            rows += [{"subject": sid, "group": group, **r} for r in lv]
            globs.append({"subject": sid, "group": group, "excluded": "", **gl})
    pd.DataFrame(rows).to_csv(RES / "mri_reseg_level_features.csv", index=False)
    pd.DataFrame(globs).to_csv(RES / "mri_reseg_global_features.csv", index=False)
    print("features", len(globs), "subjects", len(rows), "level rows")


def cv(fset):
    assert os.environ.get("MRI_FEATURE_SET", "ds") == fset
    from joblib import Parallel, delayed
    from sklearn.model_selection import RepeatedStratifiedKFold
    import evaluate_mri as ev
    import mri_cv_v2 as c2
    out = {}
    for pos, neg, excl in TASKS:
        ids = ev.subjects[ev.subjects.isin([pos, neg]) & ~ev.subjects.index.isin(excl)].index
        y = (ev.subjects[ids] == pos).astype(int).to_numpy()
        splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=c2.REPEATS, random_state=c2.SEED).split(ids, y))
        folds = Parallel(n_jobs=8)(delayed(c2.run_fold)(ids, y, tr, te, neg) for tr, te in splits)
        oof = {}
        for k, res in enumerate(folds):
            for key, (te, p) in res.items():
                oof.setdefault(key, np.full((c2.REPEATS, len(ids)), np.nan))[k // 5, te] = p
        name = task_name(pos, neg, excl)
        out[f"{name}|ids"] = np.array(ids)
        out[f"{name}|y"] = y
        for key, P in oof.items():
            out[f"{name}|{'/'.join(key)}"] = P
        mean_csa = ev.glob.loc[ids, "mean_csa_mm2"].to_numpy()
        ctrl = ev.subjects[ev.subjects == "Control"].index
        z = [(ev.wide.loc[ids, f"csa_mm2_L{L}"] - ev.wide.loc[ctrl, f"csa_mm2_L{L}"].median())
             / max(1.4826 * (ev.wide.loc[ctrl, f"csa_mm2_L{L}"] - ev.wide.loc[ctrl, f"csa_mm2_L{L}"].median()).abs().median(), 1e-6)
             for L in ev.LEVELS]
        out[f"{name}|csa_mean"] = mean_csa
        out[f"{name}|csa_min_z"] = pd.concat(z, axis=1).min(axis=1).to_numpy()
        print(fset, name, "done", flush=True)
    np.savez(RES / f"mri_tabular_reseg_oof_{fset}.npz", **out)


def analyse():
    from sklearn.metrics import roc_auc_score
    import mri_cv_v2 as c2
    D = {s: np.load(RES / f"mri_tabular_reseg_oof_{s}.npz", allow_pickle=True) for s in ("ds", "reseg")}
    canon = json.loads((RES / "mri_hardware_sensitivity_v2.json").read_text())
    res = {"protocol": {"file": str(AMEND.relative_to(ROOT)), "sha256": hashlib.sha256(AMEND.read_bytes()).hexdigest()},
           "reproduction_max_abs_diff_vs_v2": 0.0, "tasks": {}}
    lv = pd.read_csv(RES / "mri_reseg_level_features.csv")
    res["reseg_level_rows"] = int(len(lv))
    res["reseg_levels_with_missing_descriptors"] = int(lv.csa_mm2.isna().sum())
    worst = 0.0
    for pos, neg, excl in TASKS:
        name = task_name(pos, neg, excl)
        ds, rs = D["ds"], D["reseg"]
        assert (ds[f"{name}|ids"] == rs[f"{name}|ids"]).all()
        y = ds[f"{name}|y"]
        rng = np.random.default_rng(c2.BOOT_SEED)
        boots = [rng.choice(len(y), len(y)) for _ in range(c2.BOOT)]
        boots = [b for b in boots if 0 < y[b].sum() < len(b)]
        block = {}
        for key in [k.split("|", 1)[1] for k in ds.files if k.startswith(name + "|") and k.count("/") == 2]:
            if not key.endswith("logistic_regression"):
                continue
            cond_fs = key.rsplit("/", 1)[0]
            Pd, Pr = ds[f"{name}|{key}"], rs[f"{name}|{key}"]
            a_d = float(np.mean([roc_auc_score(y, p) for p in Pd]))
            a_r = float(np.mean([roc_auc_score(y, p) for p in Pr]))
            bd = np.array([np.mean([roc_auc_score(y[b], p[b]) for p in Pd]) for b in boots])
            br = np.array([np.mean([roc_auc_score(y[b], p[b]) for p in Pr]) for b in boots])
            c = canon["tasks"][name]["primary_logistic_regression"][cond_fs]["logistic_regression"]["auroc"]
            worst = max(worst, abs(round(a_d, 3) - round(c, 3)))
            block[cond_fs] = {"dataset_mask": round(a_d, 3), "dataset_mask_ci95": [round(float(np.percentile(bd, q)), 3) for q in (2.5, 97.5)],
                              "reseg": round(a_r, 3), "reseg_ci95": [round(float(np.percentile(br, q)), 3) for q in (2.5, 97.5)],
                              "dataset_minus_reseg": round(a_d - a_r, 3),
                              "diff_ci95": [round(float(np.percentile(bd - br, q)), 3) for q in (2.5, 97.5)]}
        csa = {}
        for s in ("ds", "reseg"):
            for f, sign in (("csa_mean", -1), ("csa_min_z", -1)):
                v = D[s][f"{name}|{f}"].astype(float)
                ok = ~np.isnan(v)
                csa[f"{f}_{'dataset_mask' if s == 'ds' else 'reseg'}"] = round(float(roc_auc_score(y[ok], sign * v[ok])), 3)
        res["tasks"][name] = {"n_pos": int(y.sum()), "n_neg": int(len(y) - y.sum()), "logistic_regression": block,
                              "csa_only_auroc_smaller_csa_positive": csa}
    res["reproduction_max_abs_diff_vs_v2"] = worst
    s = res["tasks"]["SCI_vs_CSM"]["logistic_regression"]
    t1 = s["original/level_raw"]
    t2a, t2b = s["masked/level_raw"], s["masked/normative_deviation"]
    t3 = res["tasks"]["SCI_vs_Control"]["logistic_regression"]["masked/level_raw"]
    excl0 = lambda ci: ci[0] > 0 or ci[1] < 0
    res["rules"] = {
        "T1_original_sci_csm_depends_on_dataset_masks": bool(abs(t1["dataset_minus_reseg"]) >= 0.10 and excl0(t1["diff_ci95"])),
        "T2_masked_near_chance_robust": bool(t2a["reseg"] <= 0.65 and t2b["reseg"] <= 0.65),
        "T2_masked_conclusion_depends_on_masks": bool(any(t["reseg"] >= 0.70 and t["reseg_ci95"][0] > 0.55 for t in (t2a, t2b))),
        "T3_masked_sci_control_drop_from_dataset_masks": bool(t3["dataset_minus_reseg"] >= 0.10 and excl0(t3["diff_ci95"])),
    }
    (RES / "mri_tabular_reseg.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "features":
        features()
    elif step == "cv":
        cv(sys.argv[2])
    elif step == "analyse":
        analyse()
    elif step == "all":
        features()
        for s in ("ds", "reseg"):
            subprocess.run([sys.executable, __file__, "cv", s], check=True, env={**os.environ, "MRI_FEATURE_SET": s})
        analyse()
