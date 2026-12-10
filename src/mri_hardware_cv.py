"""P2 step 3 - hardware-aware re-run of the nested cross-validation in mri_ml.py.

Feature sets (as in mri_ml.py): global cord measures, raw level-wise measures (4 features x C1-T2),
normative-deviation summary (6 features; norm fitted on training-fold controls).
Conditions:
  original  - unchanged features.
  masked    - for every subject, levels flagged as hardware and their +-1 neighbours are set to
              missing before any fitting; missing values are imputed inside the training folds
              (median imputer in each pipeline). Global measures are recomputed as means over the
              unmasked levels (cord volume and whole-cord heterogeneity cannot be masked).
  remote    - negative control: only levels >= 2 away from hardware are kept and summarised
              position-free (median / min / max of each raw feature), so neither the injured level
              nor the missingness pattern can carry the signal. Subjects without hardware keep all levels.
Uncertainty: out-of-fold predictions per repeat; AUROC per repeat on pooled OOF scores, averaged over
repeats; 95% CI from 1000 patient-level bootstrap resamples of subjects (same resample for all repeats).
Seeds fixed (20261018 for CV, 20261019 for the bootstrap). Output: results/mri_hardware_sensitivity.json.
"""
from pathlib import Path
import json, sys, warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).parent))
import evaluate_mri as ev
from mri_phenotype import FEATURES, robust_stats
from mri_ml import learners, SEED

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "mri_hardware_sensitivity.json"
REPEATS, BOOT = 5, 1000
warnings.filterwarnings("ignore")

hw = pd.read_csv(ROOT / "results" / "mri_hardware_levels.csv")
hw_levels = hw[hw.hardware_flag == 1].groupby("subject")["level"].apply(set).to_dict()


def distance(sid, L):
    s = hw_levels.get(sid)
    return min(abs(L - h) for h in s) if s else 99


def masked_wide():
    w = ev.wide.copy()
    n = 0
    for sid in w.index:
        for L in ev.LEVELS:
            if distance(sid, L) <= 1:
                w.loc[sid, [f"{f}_L{L}" for f in FEATURES]] = np.nan
                n += 1
    return w, n


def global_from(w):
    g = pd.DataFrame(index=w.index)
    for f in ["csa_mm2", "t2_rel", "t2_heterogeneity"]:
        g[f"mean_{f}"] = w[[f"{f}_L{L}" for L in ev.LEVELS]].mean(axis=1)
    return g


def remote_summary():
    rows = {}
    for sid in ev.wide.index:
        keep = [L for L in ev.LEVELS if distance(sid, L) >= 2]
        r = {}
        for f in FEATURES:
            v = ev.wide.loc[sid, [f"{f}_L{L}" for L in keep]].astype(float)
            r.update({f"{f}_median": v.median(), f"{f}_min": v.min(), f"{f}_max": v.max()})
        r["n_remote_levels"] = len(keep)
        rows[sid] = r
    d = pd.DataFrame(rows).T
    return d.drop(columns="n_remote_levels"), d.n_remote_levels


def deviation_summary(w, train_ctrl, idx):
    """Same as evaluate_mri.deviation_summary but on a given (possibly masked) wide matrix."""
    st = {(f, L): robust_stats(ev.wide.loc[train_ctrl, f"{f}_L{L}"].to_numpy()) for f in FEATURES for L in ev.LEVELS}

    def scores(sids, mat):
        out = {}
        for s in sids:
            z = np.array([[(mat.at[s, f"{f}_L{L}"] - st[(f, L)][0]) / st[(f, L)][1] for f in FEATURES] for L in ev.LEVELS])
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out[s] = (z, np.sqrt(np.nanmean(z ** 2, axis=1)))
        return out

    thr = np.quantile([np.nanmax(v[1]) for v in scores(train_ctrl, ev.wide).values()], 0.95)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s, (z, lvl) in scores(idx, w).items():
            rows.append([np.nanmax(lvl), np.nansum(lvl > thr), np.nanmin(z[:, 0]), np.nanmax(z[:, 1]),
                         np.nanmax(z[:, 2]), np.nanmin(z[:, 3])])
    return pd.DataFrame(rows, index=idx, columns=["peak_score", "abnormal_levels", "min_csa_z", "max_t2_rel_z",
                                                  "max_t2_het_z", "min_t1t2_z"])


W_MASK, N_MASKED = masked_wide()
G_MASK = global_from(W_MASK)
REMOTE, N_REMOTE = remote_summary()


def fold_sets(tr_ids, te_ids, ctrl):
    return {
        ("original", "global"): (ev.glob.loc[tr_ids], ev.glob.loc[te_ids]),
        ("original", "level_raw"): (ev.wide.loc[tr_ids], ev.wide.loc[te_ids]),
        ("original", "normative_deviation"): (deviation_summary(ev.wide, ctrl, tr_ids), deviation_summary(ev.wide, ctrl, te_ids)),
        ("masked", "global"): (G_MASK.loc[tr_ids], G_MASK.loc[te_ids]),
        ("masked", "level_raw"): (W_MASK.loc[tr_ids], W_MASK.loc[te_ids]),
        ("masked", "normative_deviation"): (deviation_summary(W_MASK, ctrl, tr_ids), deviation_summary(W_MASK, ctrl, te_ids)),
        ("remote_negative_control", "remote_level_summary"): (REMOTE.loc[tr_ids], REMOTE.loc[te_ids]),
    }


def run_fold(ids, y, tr, te, neg):
    tr_ids, te_ids = ids[tr], ids[te]
    ctrl = ev.subjects[ev.subjects == "Control"].index
    ctrl = ctrl.intersection(tr_ids) if neg == "Control" else ctrl
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    out = {}
    for key, (Xtr, Xte) in fold_sets(tr_ids, te_ids, ctrl).items():
        for name, (model, grid) in learners().items():
            gs = GridSearchCV(clone(model), grid, cv=inner, scoring="roc_auc").fit(Xtr.astype(float), y[tr])
            p = gs.decision_function(Xte.astype(float)) if name == "svm_rbf" else gs.predict_proba(Xte.astype(float))[:, 1]
            out[key + (name,)] = (te, p)
    return out


def task(pos, neg, exclude=()):
    ids = ev.subjects[ev.subjects.isin([pos, neg]) & ~ev.subjects.index.isin(exclude)].index
    y = (ev.subjects[ids] == pos).astype(int).to_numpy()
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=REPEATS, random_state=SEED)
    splits = list(cv.split(ids, y))
    folds = Parallel(n_jobs=8)(delayed(run_fold)(ids, y, tr, te, neg) for tr, te in splits)
    oof = {}
    for k_fold, res in enumerate(folds):
        r = k_fold // 5
        for key, (te, p) in res.items():
            oof.setdefault(key, np.full((REPEATS, len(ids)), np.nan))[r, te] = p
    rng = np.random.default_rng(20261019)
    boots = [rng.choice(len(ids), len(ids)) for _ in range(BOOT)]
    boots = [b for b in boots if 0 < y[b].sum() < len(b)]
    out = {}
    for key, P in oof.items():
        point = float(np.mean([roc_auc_score(y, p) for p in P]))
        bs = [np.mean([roc_auc_score(y[b], p[b]) for p in P]) for b in boots]
        out.setdefault(key[0], {}).setdefault(key[1], {})[key[2]] = {
            "auroc": point, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    hw_pos = int(sum(bool(hw_levels.get(s)) for s in ids[y == 1])); hw_neg = int(sum(bool(hw_levels.get(s)) for s in ids[y == 0]))
    return {"n_pos": int(y.sum()), "n_neg": int(len(y) - y.sum()), "excluded": list(exclude),
            "with_hardware": {pos: hw_pos, neg: hw_neg},
            "hardware_only_auroc": float(roc_auc_score(y, [len(hw_levels.get(s, ())) for s in ids])),
            "bootstrap_resamples_used": len(boots), "results": out}


def best(res):
    """Best learner per condition x feature set (by point AUROC) with its CI."""
    out = {}
    for cond, d in res.items():
        for fs, m in d.items():
            k = max(m, key=lambda x: m[x]["auroc"])
            out[f"{cond}/{fs}"] = {"best_learner": k, **m[k],
                                   "range_over_learners": [min(v["auroc"] for v in m.values()), max(v["auroc"] for v in m.values())]}
    return out


if __name__ == "__main__":
    res = {"design": __doc__.strip().split("\n\n")[1], "repeats": REPEATS, "bootstrap": BOOT,
           "level_feature_blocks_masked": int(N_MASKED),
           "remote_levels_per_hardware_subject": {k: int(v) for k, v in N_REMOTE[[s for s in N_REMOTE.index if hw_levels.get(s)]].describe()[["min", "50%", "max"]].items()},
           "tasks": {}}
    for pos, neg, excl in [("SCI", "Control", ()), ("CSM", "Control", ()), ("SCI", "CSM", ()), ("SCI", "CSM", ("CSM_91",))]:
        name = f"{pos}_vs_{neg}" + ("_without_CSM_91" if excl else "")
        r = task(pos, neg, excl)
        r["best_by_condition"] = best(r["results"])
        res["tasks"][name] = r
        print(name, json.dumps({k: (round(v["auroc"], 3), [round(c, 3) for c in v["ci95"]]) for k, v in r["best_by_condition"].items()}),
              "hw-only", round(r["hardware_only_auroc"], 3), flush=True)
    OUT.write_text(json.dumps(res, indent=2))
