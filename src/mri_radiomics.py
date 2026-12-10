"""Method-matched radiomics audit (results/mri_dl_prereg_amendment4.json, exploratory).

Steps
  extract  : PyRadiomics features (results/mri_radiomics/radiomics_params.yaml) for T1 and T2 inside the dataset
             mask, the uniform re-segmentation mask (amendment 3), and both masks with hardware levels +-1 removed.
  cv       : patient-level 5 x 4 repeated StratifiedGroupKFold with the protocol's folds; primary learner =
             automated choice among penalised logistic regression, random forest and gradient boosting;
             H2O AutoML as a secondary learner for four conditions.
  split    : single 70/15/15 split variability (sensitivity).
  analyse  : AUROC, bootstrap CIs and paired contrasts -> results/mri_radiomics/radiomics_results.json

Usage: python src/mri_radiomics.py [extract|cv|h2o|split|analyse|all]
"""
from pathlib import Path
import hashlib, json, logging, sys, time, warnings
from multiprocessing import Pool
import numpy as np
import pandas as pd
import nibabel as nib

sys.path.insert(0, str(Path(__file__).parent))
from mri_dl_data import load, folder_of
from mri_dl_reseg import seg_path, level_slices

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "mri_radiomics"
PARAMS = OUT / "radiomics_params.yaml"
AMEND = ROOT / "results" / "mri_dl_prereg_amendment4.json"
SEED, BOOT, BOOT_SEED, SPLIT_SEED = 20261112, 2000, 20261113, 20261114
TASKS = {"sci_control": ("SCI", "Control"), "sci_csm": ("SCI", "CSM")}
DUP = ("SCI_90", "CSM_91")
MASKS = ["ds", "sct", "ds_nohw", "sct_nohw"]
GROUPS = ["all", "shape", "noshape", "nohw"]
H2O_CONDS = ["rad_ds_all", "rad_ds_shape", "rad_ds_noshape", "rad_sct_all"]
K_BEST = 50


# ---------------------------------------------------------------- feature extraction
def pseudo_sets(meta):
    """Level sets to remove per (subject, task): real hardware levels, or pseudo levels drawn as in the protocol."""
    from mri_dl_train import pseudo_levels
    out = {}
    for task, (pos, neg) in TASKS.items():
        idx = np.flatnonzero(meta.group.isin([pos, neg]).to_numpy())
        for i, lv in pseudo_levels(meta, idx).items():
            out[(meta.subject[i], task)] = sorted(int(v) for v in lv)
    return out


def _extract_one(job):
    import SimpleITK as sitk
    from radiomics import featureextractor
    logging.getLogger("radiomics").setLevel(logging.ERROR)
    sid, grp, key, task, levels = job
    f = folder_of(sid, grp)
    old_im = nib.load(f / "KMK_seg_T2space.nii")
    old = np.asarray(old_im.dataobj) > 0
    base = key.split("_")[0]
    if base == "ds":
        m = old.copy()
    else:
        im = nib.load(seg_path(sid))
        assert np.allclose(im.affine, old_im.affine, atol=1e-3), sid
        m = np.asarray(im.dataobj) > 0.5
    if key.endswith("_nohw"):
        lab = np.rint(np.asarray(nib.load(f / "KMK_seg_T2space_labeled.nii").dataobj)).astype(int)
        z = level_slices(old, lab, sorted({L + d for L in levels for d in (-1, 0, 1)}))
        m[:, :, z] = False
    ex = featureextractor.RadiomicsFeatureExtractor(str(PARAMS))
    row = {"subject": sid, "mask": key, "task": task, "mask_voxels": int(m.sum())}
    for mod, fname in [("T2", "MAVT2N4.nii"), ("T1", "t12t2.nii")]:
        img = sitk.ReadImage(str(f / fname))
        msk = sitk.GetImageFromArray(m.transpose(2, 1, 0).astype(np.uint8))
        msk.CopyInformation(img)
        try:
            r = ex.execute(img, msk)
            row.update({f"{mod}__{k}": float(np.asarray(v).reshape(-1)[0]) for k, v in r.items()
                        if not k.startswith("diagnostics")})
        except Exception as e:                     # recorded, not repaired
            row[f"{mod}__error"] = str(e)[:200]
    return row


def extract(workers=8):
    _, _, _, meta = load()
    ps = pseudo_sets(meta)
    jobs = []
    for sid, grp, hw in zip(meta.subject, meta.group, meta.hardware):
        jobs += [(sid, grp, k, "any", []) for k in ("ds", "sct")]
        tasks = [t for t, (p, n) in TASKS.items() if grp in (p, n)]
        sets = {t: ps[(sid, t)] for t in tasks}
        if hw == 1 or len({json.dumps(v) for v in sets.values()}) == 1:
            jobs += [(sid, grp, k, "any", sets[tasks[0]]) for k in ("ds_nohw", "sct_nohw")]
        else:                                       # pseudo levels differ between tasks
            jobs += [(sid, grp, k, t, sets[t]) for t in tasks for k in ("ds_nohw", "sct_nohw")]
    t0 = time.time()
    with Pool(workers) as p:
        rows = p.map(_extract_one, jobs, chunksize=2)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "features.csv.gz", index=False)
    import radiomics, SimpleITK
    info = {"pyradiomics": radiomics.__version__, "SimpleITK": SimpleITK.Version.VersionString(),
            "params_sha256": hashlib.sha256(PARAMS.read_bytes()).hexdigest(), "n_jobs": len(jobs),
            "n_errors": int(d.filter(like="__error").notna().any(axis=1).sum()) if d.filter(like="__error").shape[1] else 0,
            "minutes": round((time.time() - t0) / 60, 1),
            "pseudo_levels": {f"{s}|{t}": v for (s, t), v in ps.items()}}
    (OUT / "extract_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "pseudo_levels"}))


# ---------------------------------------------------------------- design matrices
def matrix(feat, meta, cond, task):
    """Rows ordered as meta.subject restricted to the task; columns per condition."""
    _, mask, group = cond.split("_", 2)
    t2only = group.endswith("_t2")
    group = group.replace("_t2", "")
    key = f"{mask}_nohw" if group == "nohw" else mask
    d = feat[feat["mask"] == key]
    d = pd.concat([d[d.task == "any"], d[d.task == task]]).drop_duplicates("subject", keep="last").set_index("subject")
    cols = [c for c in d.columns if c.startswith("T2__") or (c.startswith("T1__") and not t2only)]
    cols = [c for c in cols if not c.endswith("__error")]
    shape = [c for c in cols if "_shape_" in c]
    shape_t2 = [c for c in shape if c.startswith("T2__")]
    nonshape = [c for c in cols if "_shape_" not in c]
    use = {"all": shape_t2 + nonshape, "nohw": shape_t2 + nonshape, "shape": shape_t2, "noshape": nonshape}[group]
    pos, neg = TASKS[task]
    sub = meta[meta.group.isin([pos, neg])]
    X = d.loc[sub.subject, use].to_numpy(float)
    y = (sub.group.to_numpy() == pos).astype(int)
    return X, y, sub.subject.to_numpy(), sub.index.to_numpy()


def folds(meta, idx, y, repeat):
    from sklearn.model_selection import StratifiedGroupKFold
    groups = np.array([DUP[0] if meta.subject[i] == DUP[1] else meta.subject[i] for i in idx])
    return list(StratifiedGroupKFold(4, shuffle=True, random_state=SEED + repeat).split(np.zeros(len(idx)), y, groups)), groups


# ---------------------------------------------------------------- learners
def learners(n_feat, seed):
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    k = min(K_BEST, n_feat)

    def pre():
        return [SimpleImputer(strategy="median"), VarianceThreshold(0.0), StandardScaler(), SelectKBest(f_classif, k=k)]
    return {
        "logistic": make_pipeline(*pre(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000)),
        "random_forest": make_pipeline(*pre(), RandomForestClassifier(500, class_weight="balanced", min_samples_leaf=2,
                                                                      random_state=seed, n_jobs=4)),
        "gradient_boosting": make_pipeline(*pre(), HistGradientBoostingClassifier(class_weight="balanced", random_state=seed)),
    }


def clean(Xtr, Xte):
    """Drop columns with any non-finite training value or zero training variance (training fold only)."""
    ok = np.isfinite(Xtr).all(0)
    ok &= np.nanstd(np.where(np.isfinite(Xtr), Xtr, np.nan), 0) > 0
    Xte = np.where(np.isfinite(Xte), Xte, np.nan)
    return Xtr[:, ok], Xte[:, ok]


def to_logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_auto(Xtr, ytr, gtr, seed):
    """Choose among the three learners by inner 3-fold grouped CV AUROC, refit the best on the whole training fold."""
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import roc_auc_score
    from sklearn.base import clone
    cand = learners(Xtr.shape[1], seed)
    inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(Xtr, ytr, gtr))
    score = {}
    for name, est in cand.items():
        oof = np.full(len(ytr), np.nan)
        for a, b in inner:
            m = clone(est).fit(Xtr[a], ytr[a])
            oof[b] = m.predict_proba(Xtr[b])[:, 1]
        score[name] = roc_auc_score(ytr, oof)
    best = max(score, key=score.get)
    fitted = {name: clone(est).fit(Xtr, ytr) for name, est in cand.items()}
    return best, fitted, score


def cv():
    _, _, _, meta = load()
    feat = pd.read_csv(OUT / "features.csv.gz", low_memory=False)
    conds = [f"rad_{m}_{g}" for m in ("ds", "sct") for g in GROUPS] + ["rad_ds_all_t2", "rad_sct_all_t2"]
    rows, choice = [], []
    for task in TASKS:
        for cond in conds:
            X, y, subj, idx = matrix(feat, meta, cond, task)
            for r in range(5):
                fl, groups = folds(meta, idx, y, r)
                for f, (tr, te) in enumerate(fl):
                    seed = SEED + 100 * r + f
                    Xtr, Xte = clean(X[tr], X[te])
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        best, fitted, score = fit_auto(Xtr, y[tr], groups[tr], seed)
                    for name, m in fitted.items():
                        lg = to_logit(m.predict_proba(Xte)[:, 1])
                        rows += [{"task": task, "condition": cond, "learner": name, "repeat": r, "fold": f,
                                  "subject": subj[j], "y": int(y[j]), "logit": float(l)} for j, l in zip(te, lg)]
                    lg = to_logit(fitted[best].predict_proba(Xte)[:, 1])
                    rows += [{"task": task, "condition": cond, "learner": "auto", "repeat": r, "fold": f,
                              "subject": subj[j], "y": int(y[j]), "logit": float(l)} for j, l in zip(te, lg)]
                    choice.append({"task": task, "condition": cond, "repeat": r, "fold": f, "chosen": best,
                                   "n_features_after_cleaning": int(Xtr.shape[1]), **{f"inner_auc_{k}": v for k, v in score.items()}})
            print(task, cond, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "oof_radiomics.csv", index=False)
    pd.DataFrame(choice).to_csv(OUT / "learner_choice.csv", index=False)


def h2o_cv():
    import h2o
    from h2o.automl import H2OAutoML
    _, _, _, meta = load()
    feat = pd.read_csv(OUT / "features.csv.gz", low_memory=False)
    h2o.init(nthreads=8, max_mem_size="8G", verbose=False)
    h2o.no_progress()
    out = OUT / "oof_h2o.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {(r["task"], r["condition"], r["repeat"], r["fold"]) for r in rows}
    for task in TASKS:
        for cond in H2O_CONDS:
            X, y, subj, idx = matrix(feat, meta, cond, task)
            for r in range(5):
                fl, _ = folds(meta, idx, y, r)
                for f, (tr, te) in enumerate(fl):
                    if (task, cond, r, f) in done:
                        continue
                    seed = SEED + 100 * r + f
                    Xtr, Xte = clean(X[tr], X[te])
                    cols = [f"x{i}" for i in range(Xtr.shape[1])]
                    dtr = pd.DataFrame(Xtr, columns=cols); dtr["y"] = y[tr].astype(str)
                    ftr = h2o.H2OFrame(dtr); ftr["y"] = ftr["y"].asfactor()
                    fte = h2o.H2OFrame(pd.DataFrame(Xte, columns=cols))
                    aml = H2OAutoML(max_models=10, seed=seed, nfolds=5, balance_classes=True,
                                    exclude_algos=["DeepLearning"], sort_metric="AUC", verbosity=None)
                    aml.train(x=cols, y="y", training_frame=ftr)
                    p = aml.leader.predict(fte).as_data_frame()["p1"].to_numpy()
                    rows += [{"task": task, "condition": cond, "learner": "h2o_automl", "repeat": r, "fold": f,
                              "subject": subj[j], "y": int(y[j]), "logit": float(l),
                              "leader": aml.leader.model_id.split("_AutoML")[0]} for j, l in zip(te, to_logit(p))]
                    pd.DataFrame(rows).to_csv(out, index=False)
                    h2o.remove_all()
            print("h2o", task, cond, flush=True)
    (OUT / "h2o_info.json").write_text(json.dumps({"h2o": h2o.__version__}))
    h2o.cluster().shutdown()


# ---------------------------------------------------------------- single-split sensitivity
def single_split():
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score
    _, _, _, meta = load()
    feat = pd.read_csv(OUT / "features.csv.gz", low_memory=False)
    X, y, subj, idx = matrix(feat, meta, "rad_ds_all", "sci_control")
    rng = np.random.default_rng(SPLIT_SEED)
    res = []
    for s in range(200):
        seed = int(rng.integers(1 << 31))
        tr, te = train_test_split(np.arange(len(y)), test_size=0.15, stratify=y, random_state=seed)
        Xtr, Xte = clean(X[tr], X[te])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            best, fitted, _ = fit_auto(Xtr, y[tr], subj[tr], seed)
        p = fitted[best].predict_proba(Xte)[:, 1]
        res.append({"split": s, "n_test_sci": int(y[te].sum()), "n_test_control": int((1 - y[te]).sum()),
                    "test_auroc": float(roc_auc_score(y[te], p)), "chosen": best})
    pd.DataFrame(res).to_csv(OUT / "single_split.csv", index=False)


# ---------------------------------------------------------------- summaries
def analyse():
    from mri_dl_analyse import wide_scores, auc_mean, boot_indices, ci, threshold_metrics
    from sklearn.metrics import roc_auc_score
    _, _, _, meta = load()
    oof = pd.read_csv(OUT / "oof_radiomics.csv")
    if (OUT / "oof_h2o.csv").exists():
        oof = pd.concat([oof, pd.read_csv(OUT / "oof_h2o.csv").drop(columns=["leader"])])
    hwpos = set(meta[meta.hardware == 1].subject)
    res = {"protocol": {"file": str(AMEND.relative_to(ROOT)), "sha256": hashlib.sha256(AMEND.read_bytes()).hexdigest()},
           "extract_info": {k: v for k, v in json.loads((OUT / "extract_info.json").read_text()).items() if k != "pseudo_levels"},
           "discrimination": {}, "paired_contrasts": {}}
    pairs = [("rad_ds_all", "rad_sct_all"), ("rad_ds_all", "rad_ds_noshape"), ("rad_sct_all", "rad_sct_noshape"),
             ("rad_ds_all", "rad_ds_nohw"), ("rad_sct_all", "rad_sct_nohw"), ("rad_ds_shape", "rad_sct_shape")]
    comps = {"SCI vs control": ("sci_control", None), "SCI vs CSM": ("sci_csm", None),
             "SCI vs CSM, hardware-positive only": ("sci_csm", hwpos)}
    for lname, d in oof.groupby("learner"):
        rng = np.random.default_rng(BOOT_SEED)
        res["discrimination"][lname], res["paired_contrasts"][lname] = {}, {}
        for cname, (task, keep) in comps.items():
            dt = d[d.task == task]
            conds = sorted(dt.condition.unique())
            w0, y = wide_scores(dt, task, conds[0], keep)
            idxs = boot_indices(y, rng)
            boots, block = {}, {}
            for c in conds:
                w, _ = wide_scores(dt, task, c, keep)
                w = w.loc[w0.index]
                boots[c] = np.array([auc_mean(w, y, i) for i in idxs])
                block[c] = {"auroc": round(auc_mean(w, y), 3), "ci95": [round(v, 3) for v in ci(boots[c])],
                            **{k: round(v, 3) for k, v in threshold_metrics(w, y).items()}}
            block["n"] = {"positive": int(y.sum()), "negative": int((1 - y).sum())}
            res["discrimination"][lname][cname] = block
            res["paired_contrasts"][lname][cname] = {
                f"{a} minus {b}": {"difference": round(block[a]["auroc"] - block[b]["auroc"], 3),
                                   "ci95": [round(v, 3) for v in ci(boots[a] - boots[b])]}
                for a, b in pairs if a in boots and b in boots}
    ch = pd.read_csv(OUT / "learner_choice.csv")
    res["learner_choice_counts"] = {f"{t}|{c}": g.chosen.value_counts().to_dict() for (t, c), g in ch.groupby(["task", "condition"])}
    if (OUT / "single_split.csv").exists():
        s = pd.read_csv(OUT / "single_split.csv")
        res["single_split_sensitivity"] = {
            "n_splits": int(len(s)), "test_sci_per_split": s.n_test_sci.value_counts().to_dict(),
            "test_auroc_median": round(float(s.test_auroc.median()), 3),
            "test_auroc_2.5_97.5": [round(float(s.test_auroc.quantile(q)), 3) for q in (0.025, 0.975)],
            "share_auroc_1.0": round(float((s.test_auroc >= 0.9999).mean()), 3)}
    if (OUT / "h2o_info.json").exists():
        res["h2o"] = json.loads((OUT / "h2o_info.json").read_text())
        h = pd.read_csv(OUT / "oof_h2o.csv")
        res["h2o"]["leader_counts"] = h.drop_duplicates(["task", "condition", "repeat", "fold"]).leader.str.split("_").str[0].value_counts().to_dict()
    (OUT / "radiomics_results.json").write_text(json.dumps(res, indent=1))
    for l in res["discrimination"]:
        for c, b in res["discrimination"][l].items():
            print(l, c, {k: v["auroc"] for k, v in b.items() if k != "n"})


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in [("extract", extract), ("cv", cv), ("h2o", h2o_cv), ("split", single_split), ("analyse", analyse)]:
        if step in (name, "all"):
            fn()
