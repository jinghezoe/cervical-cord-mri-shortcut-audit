"""Experiment 1 - does the normative deviation phenotype carry more injury
information than global cord measures or raw level-wise measures?

The normative model (control medians/MADs and the abnormality threshold) is
re-fitted inside every training fold, so test subjects never inform it.
"""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).parent))
from mri_phenotype import extract_all, FEATURES, robust_stats, ROOT

LEVELS = list(range(1, 10))                       # C1-T2, measured in >=48/50 controls
lv, gl = extract_all()
lv = lv[~lv.subject.isin(lv[lv.level > 19].subject.unique()) & lv.level.isin(LEVELS)]
subjects = lv.groupby("subject").group.first()
wide = lv.pivot_table(index="subject", columns="level", values=FEATURES)   # raw level-wise matrix
wide.columns = [f"{f}_L{l}" for f, l in wide.columns]
glob = gl.set_index("subject").loc[subjects.index, ["cord_volume_mm3", "global_t2_heterogeneity"]]
glob["mean_csa_mm2"] = lv.groupby("subject").csa_mm2.mean()


def deviation_summary(train_ctrl, idx):
    """Fit per-level normative stats on train controls; summarise subjects in idx."""
    stats = {}
    for f in FEATURES:
        for l in LEVELS:
            col = wide.loc[train_ctrl, f"{f}_L{l}"].to_numpy()
            stats[(f, l)] = robust_stats(col)

    def scores(sids):
        out = {}
        for s in sids:
            z = np.array([[(wide.at[s, f"{f}_L{l}"] - stats[(f, l)][0]) / stats[(f, l)][1]
                           for f in FEATURES] for l in LEVELS])
            lvl = np.sqrt(np.nanmean(z ** 2, axis=1))
            out[s] = (z, lvl)
        return out

    ctrl_scores = scores(train_ctrl)
    thr = np.quantile([np.nanmax(v[1]) for v in ctrl_scores.values()], 0.95)
    rows = []
    for s, (z, lvl) in scores(idx).items():
        rows.append([np.nanmax(lvl), np.nansum(lvl > thr), np.nanmin(z[:, 0]), np.nanmax(z[:, 1]),
                     np.nanmax(z[:, 2]), np.nanmin(z[:, 3])])
    return pd.DataFrame(rows, index=idx, columns=["peak_score", "abnormal_levels", "min_csa_z",
                                                  "max_t2_rel_z", "max_t2_het_z", "min_t1t2_z"])


def model():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"))


def run(pos, neg, repeats=20, seed=0):
    ids = subjects[subjects.isin([pos, neg])].index
    y = (subjects[ids] == pos).astype(int).to_numpy()
    res = {k: {"auc": [], "bacc": []} for k in ["global", "level_raw", "normative_deviation"]}
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=seed)
    for tr, te in cv.split(ids, y):
        tr_ids, te_ids = ids[tr], ids[te]
        ctrl_pool = subjects[subjects == "Control"].index.intersection(tr_ids)
        if neg != "Control":                       # SCI vs CSM: reference = all controls (never test subjects)
            ctrl_pool = subjects[subjects == "Control"].index
        sets = {
            "global": (glob.loc[tr_ids], glob.loc[te_ids]),
            "level_raw": (wide.loc[tr_ids], wide.loc[te_ids]),
            "normative_deviation": (deviation_summary(ctrl_pool, tr_ids), deviation_summary(ctrl_pool, te_ids)),
        }
        for k, (Xtr, Xte) in sets.items():
            m = model().fit(Xtr, y[tr])
            p = m.predict_proba(Xte)[:, 1]
            res[k]["auc"].append(roc_auc_score(y[te], p))
            res[k]["bacc"].append(balanced_accuracy_score(y[te], (p > 0.5).astype(int)))
    return {k: {m: [float(np.mean(v[m])), float(np.std(v[m]))] for m in v} for k, v in res.items()}, int(y.sum()), int(len(y) - y.sum())


if __name__ == "__main__":
    out = {}
    for pos, neg in [("SCI", "Control"), ("CSM", "Control"), ("SCI", "CSM")]:
        r, npos, nneg = run(pos, neg)
        out[f"{pos}_vs_{neg}"] = {"n_pos": npos, "n_neg": nneg, **r}
        print(pos, "vs", neg, npos, nneg)
        for k, v in r.items():
            print(f"  {k:20s} AUROC {v['auc'][0]:.3f}±{v['auc'][1]:.3f}  bal.acc {v['bacc'][0]:.3f}")
    (ROOT / "results" / "exp1_mri_classification.json").write_text(json.dumps(out, indent=2))
