"""Hardware readability and evaluation-design tests (results/mri_dl_prereg_amendment5.json, exploratory).

Steps
  hw      : test 1, CSM only, hardware present vs absent from the amendment 4 features (5 x 4 grouped CV)
  hw_h2o  : test 1 secondary learner (H2O AutoML) for hw_ds_all
  levels  : test 2 extraction, one radiomics sample per vertebral level inside the dataset mask (SCI and control)
  design  : test 2, non-grouped vs patient-grouped evaluation (200 single 85/15 splits each; 5 x 4 CV each)
  analyse : AUROC, CIs, contrasts, rule inputs -> results/mri_radiomics/amendment5_results.json

Usage: python src/mri_radiomics_a5.py [hw|hw_h2o|levels|design|analyse|all]
"""
from pathlib import Path
import hashlib, json, logging, sys, time, warnings
from multiprocessing import Pool
import numpy as np
import pandas as pd
import nibabel as nib

sys.path.insert(0, str(Path(__file__).parent))
from mri_dl_data import load, folder_of
from mri_radiomics import OUT, PARAMS, SEED, BOOT, BOOT_SEED, learners, clean, to_logit

ROOT = Path(__file__).resolve().parents[1]
AMEND = ROOT / "results" / "mri_dl_prereg_amendment5.json"
SPLIT_SEED = 20261115
N_SPLITS = 200
HW_CONDS = {"hw_ds_all": ("ds", "all"), "hw_ds_shape": ("ds", "shape"), "hw_ds_noshape": ("ds", "noshape"),
            "hw_sct_all": ("sct", "all"), "hw_ds_nohw": ("ds_nohw", "all"), "hw_sct_nohw": ("sct_nohw", "all")}


def feature_cols(columns, group):
    cols = [c for c in columns if (c.startswith("T2__") or c.startswith("T1__")) and not c.endswith("__error")]
    shape_t2 = [c for c in cols if "_shape_" in c and c.startswith("T2__")]
    nonshape = [c for c in cols if "_shape_" not in c]
    return {"all": shape_t2 + nonshape, "shape": shape_t2, "noshape": nonshape}[group]


def fit_best(Xtr, ytr, gtr, seed):
    """Amendment 4 automated selection (inner 3-fold StratifiedGroupKFold AUROC); refit only the chosen learner."""
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import roc_auc_score
    from sklearn.base import clone
    cand = learners(Xtr.shape[1], seed)
    inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(Xtr, ytr, gtr))
    score = {}
    for name, est in cand.items():
        oof = np.full(len(ytr), np.nan)
        for a, b in inner:
            oof[b] = clone(est).fit(Xtr[a], ytr[a]).predict_proba(Xtr[b])[:, 1]
        score[name] = roc_auc_score(ytr, oof)
    best = max(score, key=score.get)
    return best, clone(cand[best]).fit(Xtr, ytr)


def predict(model, X):
    return to_logit(model.predict_proba(X)[:, 1])


# ---------------------------------------------------------------- test 1
def hw_data(cond):
    _, _, _, meta = load()
    feat = pd.read_csv(OUT / "features.csv.gz", low_memory=False)
    mask, group = HW_CONDS[cond]
    csm = meta[meta.group == "CSM"]
    d = feat[(feat["mask"] == mask)]
    d = pd.concat([d[d.task == "any"], d[d.task == "sci_csm"]]).drop_duplicates("subject", keep="last").set_index("subject")
    X = d.loc[csm.subject, feature_cols(d.columns, group)].to_numpy(float)
    return X, csm.hardware.to_numpy().astype(int), csm.subject.to_numpy()


def hw_folds(y, subj, r):
    from sklearn.model_selection import StratifiedGroupKFold
    return list(StratifiedGroupKFold(4, shuffle=True, random_state=SEED + r).split(np.zeros(len(y)), y, subj))


def hw():
    rows, choice = [], []
    for cond in HW_CONDS:
        X, y, subj = hw_data(cond)
        for r in range(5):
            for f, (tr, te) in enumerate(hw_folds(y, subj, r)):
                seed = SEED + 100 * r + f
                Xtr, Xte = clean(X[tr], X[te])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    best, m = fit_best(Xtr, y[tr], subj[tr], seed)
                rows += [{"condition": cond, "learner": "auto", "repeat": r, "fold": f, "subject": subj[j],
                          "y": int(y[j]), "logit": float(l)} for j, l in zip(te, predict(m, Xte))]
                choice.append({"condition": cond, "repeat": r, "fold": f, "chosen": best})
        print("hw", cond, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "a5_hw_oof.csv", index=False)
    pd.DataFrame(choice).to_csv(OUT / "a5_hw_choice.csv", index=False)


def hw_h2o():
    import h2o
    from h2o.automl import H2OAutoML
    h2o.init(nthreads=8, max_mem_size="8G", verbose=False)
    h2o.no_progress()
    X, y, subj = hw_data("hw_ds_all")
    rows = []
    for r in range(5):
        for f, (tr, te) in enumerate(hw_folds(y, subj, r)):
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
            rows += [{"condition": "hw_ds_all", "learner": "h2o_automl", "repeat": r, "fold": f, "subject": subj[j],
                      "y": int(y[j]), "logit": float(l), "leader": aml.leader.model_id.split("_AutoML")[0]}
                     for j, l in zip(te, to_logit(p))]
            h2o.remove_all()
    pd.DataFrame(rows).to_csv(OUT / "a5_hw_oof_h2o.csv", index=False)
    h2o.cluster().shutdown()


# ---------------------------------------------------------------- test 2 extraction
def _extract_levels(job):
    import SimpleITK as sitk
    from radiomics import featureextractor
    logging.getLogger("radiomics").setLevel(logging.ERROR)
    sid, grp = job
    f = folder_of(sid, grp)
    m = np.asarray(nib.load(f / "KMK_seg_T2space.nii").dataobj) > 0
    lab = np.rint(np.asarray(nib.load(f / "KMK_seg_T2space_labeled.nii").dataobj)).astype(int)
    ex = featureextractor.RadiomicsFeatureExtractor(str(PARAMS))
    imgs = {mod: sitk.ReadImage(str(f / fn)) for mod, fn in [("T2", "MAVT2N4.nii"), ("T1", "t12t2.nii")]}
    rows = []
    for L in sorted(set(np.unique(lab[m]).tolist()) - {0}):
        lm = m & (lab == L)
        row = {"subject": sid, "group": grp, "level": int(L), "voxels": int(lm.sum())}
        for mod, img in imgs.items():
            msk = sitk.GetImageFromArray(lm.transpose(2, 1, 0).astype(np.uint8))
            msk.CopyInformation(img)
            try:
                r = ex.execute(img, msk)
                row.update({f"{mod}__{k}": float(np.real(np.asarray(v).reshape(-1)[0])) for k, v in r.items()
                            if not k.startswith("diagnostics")})
            except Exception as e:                 # recorded and dropped, not repaired
                row[f"{mod}__error"] = str(e)[:200]
        rows.append(row)
    return rows


def levels(workers=8):
    _, _, _, meta = load()
    sub = meta[meta.group.isin(["SCI", "Control"])]
    t0 = time.time()
    with Pool(workers) as p:
        out = p.map(_extract_levels, list(zip(sub.subject, sub.group)), chunksize=1)
    d = pd.DataFrame([r for rows in out for r in rows])
    d.to_csv(OUT / "a5_level_features.csv.gz", index=False)
    err = d.filter(like="__error")
    info = {"n_samples": int(len(d)), "n_failed": int(err.notna().any(axis=1).sum()) if err.shape[1] else 0,
            "minutes": round((time.time() - t0) / 60, 1),
            "params_sha256": hashlib.sha256(PARAMS.read_bytes()).hexdigest()}
    (OUT / "a5_level_info.json").write_text(json.dumps(info, indent=1))
    print(info)


def level_data():
    d = pd.read_csv(OUT / "a5_level_features.csv.gz", low_memory=False)
    err = d.filter(like="__error")
    failed = d[err.notna().any(axis=1)][["subject", "level", "voxels"]] if err.shape[1] else d.iloc[:0][["subject", "level", "voxels"]]
    d = d.drop(index=failed.index).reset_index(drop=True)
    X = d[feature_cols(d.columns, "all")].to_numpy(float)
    y = (d.group.to_numpy() == "SCI").astype(int)
    return X, y, d.subject.to_numpy(), d.level.to_numpy(), failed


# ---------------------------------------------------------------- test 2 designs
def _subject_auc(y, s, lg):
    from sklearn.metrics import roc_auc_score
    t = pd.DataFrame({"y": y, "s": s, "l": lg}).groupby("s").agg(y=("y", "first"), l=("l", "mean"))
    return float(roc_auc_score(t.y, t.l)) if t.y.nunique() == 2 else np.nan


def design():
    from sklearn.model_selection import train_test_split, StratifiedKFold, StratifiedGroupKFold
    from sklearn.metrics import roc_auc_score
    X, y, subj, lev, _ = level_data()
    n = len(y)
    us = np.unique(subj)
    ulab = np.array([y[subj == s][0] for s in us])
    rng = np.random.default_rng(SPLIT_SEED)
    seeds = [int(rng.integers(1 << 31)) for _ in range(N_SPLITS)]
    res = []
    for k, seed in enumerate(seeds):
        for dsg in ("non_grouped", "grouped"):
            if dsg == "non_grouped":
                tr, te = train_test_split(np.arange(n), test_size=0.15, stratify=y, random_state=seed)
                g = np.arange(n)
            else:
                _, ts = train_test_split(us, test_size=0.15, stratify=ulab, random_state=seed)
                te = np.flatnonzero(np.isin(subj, ts)); tr = np.flatnonzero(~np.isin(subj, ts))
                g = subj
            Xtr, Xte = clean(X[tr], X[te])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                best, m = fit_best(Xtr, y[tr], g[tr], seed)
            lg = predict(m, Xte)
            res.append({"split": k, "design": dsg, "chosen": best, "test_auroc_sample": float(roc_auc_score(y[te], lg)),
                        "test_auroc_subject": _subject_auc(y[te], subj[te], lg),
                        "n_test_samples_sci": int(y[te].sum()), "n_test_samples_control": int((1 - y[te]).sum()),
                        "n_test_subjects_sci": int(len(set(subj[te][y[te] == 1]))),
                        "n_test_subjects_control": int(len(set(subj[te][y[te] == 0]))),
                        "n_test_subjects_also_in_train": int(len(set(subj[te]) & set(subj[tr])))})
        if k % 20 == 0:
            print("split", k, flush=True)
            pd.DataFrame(res).to_csv(OUT / "a5_design_splits.csv", index=False)
    pd.DataFrame(res).to_csv(OUT / "a5_design_splits.csv", index=False)
    rows = []
    for r in range(5):
        for dsg in ("non_grouped", "grouped"):
            if dsg == "non_grouped":
                fl = list(StratifiedKFold(4, shuffle=True, random_state=SEED + r).split(X, y)); g = np.arange(n)
            else:
                fl = list(StratifiedGroupKFold(4, shuffle=True, random_state=SEED + r).split(X, y, subj)); g = subj
            for f, (tr, te) in enumerate(fl):
                seed = SEED + 100 * r + f
                Xtr, Xte = clean(X[tr], X[te])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _, m = fit_best(Xtr, y[tr], g[tr], seed)
                rows += [{"design": dsg, "repeat": r, "fold": f, "row": int(j), "subject": subj[j], "level": int(lev[j]),
                          "y": int(y[j]), "logit": float(l)} for j, l in zip(te, predict(m, Xte))]
        print("cv repeat", r, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "a5_design_cv_oof.csv", index=False)


# ---------------------------------------------------------------- analysis
def _ci(b):
    return [round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]


def _subject_boot(subj_by_class, rng):
    return [rng.choice(s, len(s)) for s in subj_by_class]


def analyse():
    from sklearn.metrics import roc_auc_score
    res = {"protocol": {"file": str(AMEND.relative_to(ROOT)), "sha256": hashlib.sha256(AMEND.read_bytes()).hexdigest()}}
    # test 1: one row per subject
    oof = pd.read_csv(OUT / "a5_hw_oof.csv")
    if (OUT / "a5_hw_oof_h2o.csv").exists():
        oof = pd.concat([oof, pd.read_csv(OUT / "a5_hw_oof_h2o.csv").drop(columns=["leader"])])
    t1 = {"n": None, "discrimination": {}, "paired_contrasts": {}}
    for lname, d in oof.groupby("learner"):
        w = d.pivot_table(index="subject", columns=["condition", "repeat"], values="logit")
        yy = d.groupby("subject").y.first().loc[w.index].to_numpy()
        t1["n"] = {"hardware": int(yy.sum()), "no_hardware": int((1 - yy).sum())}
        pos, neg = np.flatnonzero(yy == 1), np.flatnonzero(yy == 0)
        rng = np.random.default_rng(BOOT_SEED)
        idxs = [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(BOOT)]
        conds = sorted(w.columns.get_level_values(0).unique())
        auc = lambda c, i: float(np.mean([roc_auc_score(yy[i], w[c][r].to_numpy()[i]) for r in w[c].columns]))
        allidx = np.arange(len(yy))
        boots, blk = {}, {}
        for c in conds:
            boots[c] = np.array([auc(c, i) for i in idxs])
            blk[c] = {"auroc": round(auc(c, allidx), 3), "ci95": _ci(boots[c]),
                      "auroc_per_repeat": [round(float(roc_auc_score(yy, w[c][r])), 3) for r in w[c].columns]}
        t1["discrimination"][lname] = blk
        t1["paired_contrasts"][lname] = {f"{a} minus {b}": {"difference": round(blk[a]["auroc"] - blk[b]["auroc"], 3),
                                                            "ci95": _ci(boots[a] - boots[b])}
                                         for a, b in [("hw_ds_all", "hw_ds_nohw"), ("hw_ds_all", "hw_sct_all"),
                                                      ("hw_ds_all", "hw_ds_noshape")] if a in boots and b in boots}
    ch = pd.read_csv(OUT / "a5_hw_choice.csv")
    t1["learner_choice_counts"] = {c: g.chosen.value_counts().to_dict() for c, g in ch.groupby("condition")}
    res["test1_hardware_within_csm"] = t1
    # test 2
    if (OUT / "a5_design_splits.csv").exists():
        _, y, subj, lev, failed = level_data()
        s = pd.read_csv(OUT / "a5_design_splits.csv")
        t2 = {"extraction": json.loads((OUT / "a5_level_info.json").read_text()),
              "failed_samples": failed.to_dict("records"),
              "samples": {"total": int(len(y)), "sci": int(y.sum()), "control": int((1 - y).sum()),
                          "levels_per_subject_median": float(pd.Series(subj).value_counts().median()),
                          "levels_per_subject_range": [int(pd.Series(subj).value_counts().min()),
                                                       int(pd.Series(subj).value_counts().max())]},
              "single_split": {}}
        for dsg, g in s.groupby("design"):
            blk = {"n_splits": int(len(g)),
                   "sample_auroc_median": round(float(g.test_auroc_sample.median()), 3),
                   "sample_auroc_2.5_97.5": [round(float(g.test_auroc_sample.quantile(q)), 3) for q in (0.025, 0.975)],
                   "share_sample_auroc_1.0": round(float((g.test_auroc_sample >= 0.9999).mean()), 3),
                   "test_samples_sci_median_range": [float(g.n_test_samples_sci.median()), int(g.n_test_samples_sci.min()), int(g.n_test_samples_sci.max())],
                   "test_samples_control_median_range": [float(g.n_test_samples_control.median()), int(g.n_test_samples_control.min()), int(g.n_test_samples_control.max())],
                   "test_subjects_sci_median_range": [float(g.n_test_subjects_sci.median()), int(g.n_test_subjects_sci.min()), int(g.n_test_subjects_sci.max())],
                   "test_subjects_control_median_range": [float(g.n_test_subjects_control.median()), int(g.n_test_subjects_control.min()), int(g.n_test_subjects_control.max())],
                   "test_subjects_also_in_train_median": float(g.n_test_subjects_also_in_train.median()),
                   "chosen": g.chosen.value_counts().to_dict()}
            if dsg == "grouped":
                blk["subject_auroc_median"] = round(float(g.test_auroc_subject.median()), 3)
                blk["subject_auroc_2.5_97.5"] = [round(float(g.test_auroc_subject.quantile(q)), 3) for q in (0.025, 0.975)]
                blk["share_subject_auroc_1.0"] = round(float((g.test_auroc_subject >= 0.9999).mean()), 3)
            t2["single_split"][dsg] = blk
        p = s.pivot(index="split", columns="design", values="test_auroc_sample")
        dd = p.non_grouped - p.grouped
        t2["single_split"]["non_grouped_minus_grouped"] = {
            "difference_of_medians": round(float(p.non_grouped.median() - p.grouped.median()), 3),
            "per_split_difference_median": round(float(dd.median()), 3),
            "per_split_difference_2.5_97.5": [round(float(dd.quantile(q)), 3) for q in (0.025, 0.975)]}
        if (OUT / "a5_design_cv_oof.csv").exists():
            cvo = pd.read_csv(OUT / "a5_design_cv_oof.csv")
            us = np.unique(subj)
            ulab = {u: int(y[subj == u][0]) for u in us}
            by_cls = [np.array([u for u in us if ulab[u] == c]) for c in (1, 0)]
            rows_of = {u: np.flatnonzero(subj == u) for u in us}
            L = {(dsg, r): g.sort_values("row").logit.to_numpy() for (dsg, r), g in cvo.groupby(["design", "repeat"])}
            def cv_auc(dsg, idx):
                return float(np.mean([roc_auc_score(y[idx], L[(dsg, r)][idx]) for r in range(5)]))
            rng = np.random.default_rng(BOOT_SEED)
            bidx = []
            for _ in range(BOOT):
                pick = np.concatenate(_subject_boot(by_cls, rng))
                bidx.append(np.concatenate([rows_of[u] for u in pick]))
            allr = np.arange(len(y))
            b = {dsg: np.array([cv_auc(dsg, i) for i in bidx]) for dsg in ("non_grouped", "grouped")}
            t2["cv"] = {dsg: {"sample_auroc": round(cv_auc(dsg, allr), 3), "ci95": _ci(b[dsg]),
                              "auroc_per_repeat": [round(float(roc_auc_score(y, L[(dsg, r)])), 3) for r in range(5)]}
                        for dsg in ("non_grouped", "grouped")}
            t2["cv"]["non_grouped_minus_grouped"] = {"difference": round(t2["cv"]["non_grouped"]["sample_auroc"] - t2["cv"]["grouped"]["sample_auroc"], 3),
                                                     "ci95": _ci(b["non_grouped"] - b["grouped"])}
            gl = cvo[cvo.design == "grouped"].groupby(["repeat", "subject"]).agg(y=("y", "first"), l=("logit", "mean")).reset_index()
            t2["cv"]["grouped"]["subject_auroc"] = round(float(np.mean([roc_auc_score(g.y, g.l) for _, g in gl.groupby("repeat")])), 3)
        res["test2_evaluation_design"] = t2
    (OUT / "amendment5_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:4000])


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in [("hw", hw), ("hw_h2o", hw_h2o), ("levels", levels), ("design", design), ("analyse", analyse)]:
        if step in (name, "all"):
            fn()
