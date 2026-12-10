"""MRI nested cross-validation v2: norms fitted inside the pipeline; logistic regression as fixed primary learner.

Fixes two issues in mri_ml.py / mri_hardware_cv.py found in review:
1. Leakage into inner tuning. The normative-deviation summary was computed from the controls of the
   whole outer training set before GridSearchCV, so inner validation folds took part in fitting the
   norms. Here the norm fitting (per-level control median/MAD -> z-scores -> 6-feature summary, incl.
   the 95th-percentile abnormality threshold) is an sklearn transformer (NormDeviation) and the first
   step of every pipeline, so norms are re-estimated from the controls of each inner training fold and
   each outer training fold. Controls are the y == 0 rows when the comparison is vs control. For
   SCI vs CSM no controls are in the task; the norms come from all 50 controls, an external reference
   that never enters training or test rows (unchanged from v1, no leakage).
   The masked condition uses the same transformer on the masked level matrix.
2. Post hoc best-learner selection. Logistic regression is the fixed primary learner; the range over
   the four learners is reported as a secondary result.
Unchanged: outer 5-fold x 5 repeats (seed 20261018), inner 3-fold grid search, pooled OOF AUROC per
repeat averaged over repeats, 1000 patient-level bootstrap resamples (seed 20261019), hardware masks,
remote-level negative control, hardware-flags-alone AUROC, SCI vs CSM with and without CSM_91.
Outputs: results/mri_hardware_sensitivity_v2.json, results/mri_ml_v2.json.
"""
from pathlib import Path
import json, sys, warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).parent))
import evaluate_mri as ev
from mri_phenotype import FEATURES
from mri_ml import learners, SEED
import mri_hardware_cv as hcv                       # masks, remote summary, hardware flags (v1 definitions)

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
REPEATS, BOOT, BOOT_SEED = hcv.REPEATS, hcv.BOOT, 20261019
PRIMARY = "logistic_regression"
LEVEL_COLS = [[f"{f}_L{L}" for f in FEATURES] for L in ev.LEVELS]       # level x feature layout
SUMMARY = ["peak_score", "abnormal_levels", "min_csa_z", "max_t2_rel_z", "max_t2_het_z", "min_t1t2_z"]
warnings.filterwarnings("ignore")


def _robust(col):
    col = col[~np.isnan(col)]
    med = np.median(col)
    return med, max(1.4826 * np.median(np.abs(col - med)), 1e-6)


class NormDeviation(BaseEstimator, TransformerMixin):
    """Level-wise normative deviation summary; norms fitted on the controls seen in fit().

    X: DataFrame with the 36 raw level-wise columns (may contain NaN for masked levels).
    Controls: rows with y == 0 when control_label == 0, or the external `reference` frame if given.
    """

    def __init__(self, reference=None, control_label=0):
        self.reference = reference
        self.control_label = control_label

    def _z(self, X):
        A = np.stack([X[cols].to_numpy(float) for cols in LEVEL_COLS], axis=1)      # n x level x feature
        return (A - self.med_) / self.mad_

    def fit(self, X, y=None):
        ctrl = self.reference if self.reference is not None else X[np.asarray(y) == self.control_label]
        A = np.stack([ctrl[cols].to_numpy(float) for cols in LEVEL_COLS], axis=1)
        self.med_ = np.empty(A.shape[1:]); self.mad_ = np.empty(A.shape[1:])
        for i in range(A.shape[1]):
            for j in range(A.shape[2]):
                self.med_[i, j], self.mad_[i, j] = _robust(A[:, i, j])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lvl = np.sqrt(np.nanmean(((A - self.med_) / self.mad_) ** 2, axis=2))
            self.thr_ = float(np.quantile(np.nanmax(lvl, axis=1), 0.95))
        self.n_controls_ = int(len(ctrl))
        return self

    def transform(self, X):
        z = self._z(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lvl = np.sqrt(np.nanmean(z ** 2, axis=2))
            out = np.column_stack([np.nanmax(lvl, 1), np.nansum(lvl > self.thr_, 1), np.nanmin(z[:, :, 0], 1),
                                   np.nanmax(z[:, :, 1], 1), np.nanmax(z[:, :, 2], 1), np.nanmin(z[:, :, 3], 1)])
        return pd.DataFrame(out, index=X.index, columns=SUMMARY)


def model_with(norm, model):
    m = clone(model)
    steps = ([("normdeviation", norm)] if norm is not None else []) + m.steps
    return Pipeline(steps)


def fold_sets(tr_ids, te_ids):
    return {
        ("original", "global"): (ev.glob, False),
        ("original", "level_raw"): (ev.wide, False),
        ("original", "normative_deviation"): (ev.wide, True),
        ("masked", "global"): (hcv.G_MASK, False),
        ("masked", "level_raw"): (hcv.W_MASK, False),
        ("masked", "normative_deviation"): (hcv.W_MASK, True),
        ("remote_negative_control", "remote_level_summary"): (hcv.REMOTE, False),
    }


def run_fold(ids, y, tr, te, neg):
    tr_ids, te_ids = ids[tr], ids[te]
    ref = None if neg == "Control" else ev.wide.loc[ev.subjects[ev.subjects == "Control"].index]
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    out = {}
    for key, (M, use_norm) in fold_sets(tr_ids, te_ids).items():
        Xtr, Xte = M.loc[tr_ids].astype(float), M.loc[te_ids].astype(float)
        for name, (model, grid) in learners().items():
            pipe = model_with(NormDeviation(reference=ref) if use_norm else None, model)
            gs = GridSearchCV(pipe, grid, cv=inner, scoring="roc_auc").fit(Xtr, y[tr])
            p = gs.decision_function(Xte) if name == "svm_rbf" else gs.predict_proba(Xte)[:, 1]
            out[key + (name,)] = (te, p)
    return out


def task(pos, neg, exclude=()):
    ids = ev.subjects[ev.subjects.isin([pos, neg]) & ~ev.subjects.index.isin(exclude)].index
    y = (ev.subjects[ids] == pos).astype(int).to_numpy()
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=REPEATS, random_state=SEED).split(ids, y))
    folds = Parallel(n_jobs=8)(delayed(run_fold)(ids, y, tr, te, neg) for tr, te in splits)
    oof, fold_auc = {}, {}
    for k, res in enumerate(folds):
        r = k // 5
        for key, (te, p) in res.items():
            oof.setdefault(key, np.full((REPEATS, len(ids)), np.nan))[r, te] = p
            fold_auc.setdefault(key, []).append(roc_auc_score(y[te], p))
    rng = np.random.default_rng(BOOT_SEED)
    boots = [rng.choice(len(ids), len(ids)) for _ in range(BOOT)]
    boots = [b for b in boots if 0 < y[b].sum() < len(b)]
    out = {}
    for key, P in oof.items():
        point = float(np.mean([roc_auc_score(y, p) for p in P]))
        bs = [np.mean([roc_auc_score(y[b], p[b]) for p in P]) for b in boots]
        out.setdefault(key[0], {}).setdefault(key[1], {})[key[2]] = {
            "auroc": point, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "fold_mean_auroc": float(np.mean(fold_auc[key])), "fold_sd_auroc": float(np.std(fold_auc[key]))}
    summary = {}
    for cond, d in out.items():
        for fs, m in d.items():
            summary[f"{cond}/{fs}"] = {"logistic_regression": m[PRIMARY],
                                       "range_over_4_learners": [min(v["auroc"] for v in m.values()),
                                                                 max(v["auroc"] for v in m.values())]}
    return {"n_pos": int(y.sum()), "n_neg": int(len(y) - y.sum()), "excluded": list(exclude),
            "hardware_only_auroc": float(roc_auc_score(y, [len(hcv.hw_levels.get(s, ())) for s in ids])),
            "bootstrap_resamples_used": len(boots), "primary_logistic_regression": summary, "all_learners": out}


def selftest():
    """The transformer must reproduce v1's deviation_summary when fitted on the same controls."""
    ctrl = ev.subjects[ev.subjects == "Control"].index
    ids = ev.subjects.index[:30]
    a = NormDeviation(reference=ev.wide.loc[ctrl]).fit(ev.wide.loc[ids]).transform(ev.wide.loc[ids])
    b = ev.deviation_summary(ctrl, ids)
    return float(np.nanmax(np.abs(a.to_numpy() - b.to_numpy())))


if __name__ == "__main__":
    diff = selftest()
    print("selftest max |v2 - v1| on identical controls:", diff, flush=True)
    assert diff < 1e-9
    res = {"design": __doc__.strip().split("\n\n")[1:3], "primary_learner": PRIMARY, "repeats": REPEATS,
           "bootstrap": BOOT, "selftest_max_abs_diff_vs_v1_transform": diff, "tasks": {}}
    for pos, neg, excl in [("SCI", "Control", ()), ("CSM", "Control", ()), ("SCI", "CSM", ()), ("SCI", "CSM", ("CSM_91",))]:
        name = f"{pos}_vs_{neg}" + ("_without_CSM_91" if excl else "")
        res["tasks"][name] = task(pos, neg, excl)
        print(name, {k: round(v["logistic_regression"]["auroc"], 3) for k, v in res["tasks"][name]["primary_logistic_regression"].items()},
              flush=True)
    (RES / "mri_hardware_sensitivity_v2.json").write_text(json.dumps(res, indent=2))
    ml = {"design": "original condition of mri_cv_v2 (norms inside the pipeline); replaces nested_cv_auroc in mri_ml.json. "
                    "SHAP and clustering in mri_ml.json involve no tuning and are unchanged.",
          "primary_learner": PRIMARY,
          "nested_cv_auroc": {t: {fs: {lrn: {"pooled_oof_auroc": v["auroc"], "ci95": v["ci95"],
                                             "fold_mean_auroc": v["fold_mean_auroc"], "fold_sd_auroc": v["fold_sd_auroc"]}
                                       for lrn, v in m.items()}
                                  for fs, m in res["tasks"][t]["all_learners"]["original"].items()}
                              for t in ["SCI_vs_Control", "CSM_vs_Control", "SCI_vs_CSM"]}}
    (RES / "mri_ml_v2.json").write_text(json.dumps(ml, indent=2))
