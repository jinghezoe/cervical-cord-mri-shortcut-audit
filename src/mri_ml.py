"""T5 / Module C - MRI machine-learning phenotype (supporting module).

1. Nested cross-validation: logistic regression, SVM, random forest and gradient
   boosting on three feature sets (global cord measures, raw level-wise
   measures, normative-deviation summary). The normative model is re-fitted on
   training-fold controls only; hyper-parameters are tuned in an inner CV.
2. SHAP by vertebral level for SCI vs control on level-wise deviation scores,
   compared with where the deviation map peaks.
3. Clustering of patients' deviation maps (k-means, GMM) with bootstrap ARI
   stability.
The module describes injury phenotype only; it makes no claim about treatment response.
"""
from pathlib import Path
import json, sys, warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, roc_auc_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).parent))
import evaluate_mri as ev                      # feature matrices and the in-fold normative model
from mri_phenotype import LEVEL_NAMES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "mri_ml.json"
SEED = 20261018
warnings.filterwarnings("ignore")


def learners():
    pre = [SimpleImputer(strategy="median"), StandardScaler()]
    return {
        "logistic_regression": (make_pipeline(*pre, LogisticRegression(max_iter=5000, class_weight="balanced")),
                                {"logisticregression__C": [0.1, 1, 10]}),
        "svm_rbf": (make_pipeline(*pre, SVC(kernel="rbf", class_weight="balanced")),
                    {"svc__C": [0.3, 1, 3], "svc__gamma": ["scale", 0.03]}),
        "random_forest": (make_pipeline(SimpleImputer(strategy="median"),
                                        RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED)),
                          {"randomforestclassifier__min_samples_leaf": [1, 3, 5]}),
        "gradient_boosting": (make_pipeline(SimpleImputer(strategy="median"),
                                            GradientBoostingClassifier(random_state=SEED)),
                              {"gradientboostingclassifier__max_depth": [1, 2],
                               "gradientboostingclassifier__n_estimators": [50, 150]}),
    }


def nested_cv(pos, neg, repeats=5):
    ids = ev.subjects[ev.subjects.isin([pos, neg])].index
    y = (ev.subjects[ids] == pos).astype(int).to_numpy()
    res = {}
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=SEED)
    for tr, te in cv.split(ids, y):
        tr_ids, te_ids = ids[tr], ids[te]
        ctrl = ev.subjects[ev.subjects == "Control"].index
        ctrl = ctrl.intersection(tr_ids) if neg == "Control" else ctrl
        sets = {"global": (ev.glob.loc[tr_ids], ev.glob.loc[te_ids]),
                "level_raw": (ev.wide.loc[tr_ids], ev.wide.loc[te_ids]),
                "normative_deviation": (ev.deviation_summary(ctrl, tr_ids), ev.deviation_summary(ctrl, te_ids))}
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
        for fs, (Xtr, Xte) in sets.items():
            for name, (model, grid) in learners().items():
                gs = GridSearchCV(clone(model), grid, cv=inner, scoring="roc_auc").fit(Xtr, y[tr])
                p = (gs.predict_proba(Xte)[:, 1] if hasattr(gs, "predict_proba") and name != "svm_rbf"
                     else gs.decision_function(Xte))
                res.setdefault(fs, {}).setdefault(name, []).append(roc_auc_score(y[te], p))
    return {fs: {m: [float(np.mean(v)), float(np.std(v))] for m, v in d.items()} for fs, d in res.items()}, \
        int(y.sum()), int(len(y) - y.sum())


def level_scores():
    z = pd.read_csv(ROOT / "results" / "mri_deviation_map.csv")
    z = z[z.level.between(1, 9)]
    m = z.pivot_table(index="subject", columns="level", values="level_score")
    m.columns = [LEVEL_NAMES[c] for c in m.columns]
    g = z.groupby("subject").group.first()
    return m, g.loc[m.index]


def shap_by_level():
    import shap
    m, g = level_scores()
    keep = g.isin(["SCI", "Control"])
    X, y = m[keep], (g[keep] == "SCI").astype(int)
    Xi = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X), columns=X.columns, index=X.index)
    clf = RandomForestClassifier(n_estimators=500, min_samples_leaf=3, class_weight="balanced",
                                 random_state=SEED).fit(Xi, y)
    sv = shap.TreeExplainer(clf).shap_values(Xi)
    sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if sv.ndim == 3 else sv)
    imp = pd.Series(np.abs(sv).mean(axis=0), index=Xi.columns)
    imp_sci = pd.Series(np.abs(sv[y.to_numpy() == 1]).mean(axis=0), index=Xi.columns)
    dev = X[y == 1].mean()                                      # SCI mean deviation per level
    ph = pd.read_csv(ROOT / "results" / "mri_phenotype.csv")
    peaks = ph[ph.group == "SCI"].peak_level.value_counts().reindex(Xi.columns, fill_value=0)
    rho = stats.spearmanr(imp, dev).statistic
    rho_peak = stats.spearmanr(imp, peaks).statistic
    # per-subject: does the subject's highest-|SHAP| level coincide with its deviation peak?
    agree = [Xi.columns[np.argmax(np.abs(sv[i]))] == X.iloc[i].idxmax() for i in np.flatnonzero(y.to_numpy() == 1)]
    return {"model": "random forest on 9 level-wise deviation scores (SCI vs control, all subjects)",
            "mean_abs_shap_by_level": imp.round(4).to_dict(),
            "mean_abs_shap_by_level_SCI_only": imp_sci.round(4).to_dict(),
            "SCI_mean_deviation_by_level": dev.round(3).to_dict(),
            "SCI_peak_level_counts": peaks.to_dict(),
            "spearman_shap_vs_mean_deviation": float(rho),
            "spearman_shap_vs_peak_counts": float(rho_peak),
            "SCI_subjects_top_shap_level_equals_deviation_peak": [int(sum(agree)), len(agree)]}, sv, Xi, y


def clustering(n_boot=200):
    m, g = level_scores()
    X = m[g.isin(["SCI", "CSM"])]
    X = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X), index=X.index, columns=X.columns)
    Z = StandardScaler().fit_transform(X)
    rng = np.random.default_rng(SEED)
    out = {}
    for k in [2, 3, 4]:
        for name, make in {"kmeans": lambda k, s: KMeans(k, n_init=20, random_state=s),
                           "gmm": lambda k, s: GaussianMixture(k, covariance_type="diag", n_init=5, random_state=s)}.items():
            lab = make(k, SEED).fit_predict(Z)
            aris = []
            for b in range(n_boot):
                idx = rng.choice(len(Z), len(Z), replace=True)
                lb = make(k, SEED + b + 1).fit(Z[idx]).predict(Z)
                aris.append(adjusted_rand_score(lab, lb))
            sizes = np.bincount(lab, minlength=k).tolist()
            out[f"{name}_k{k}"] = {"silhouette": float(silhouette_score(Z, lab)), "bootstrap_ARI_median": float(np.median(aris)),
                                   "bootstrap_ARI_iqr": [float(np.percentile(aris, 25)), float(np.percentile(aris, 75))],
                                   "cluster_sizes": sizes,
                                   "SCI_per_cluster": [int(((lab == c) & (g[X.index] == "SCI").to_numpy()).sum()) for c in range(k)]}
    best = max(out, key=lambda k: out[k]["bootstrap_ARI_median"])
    return {"subjects": "SCI + CSM (n=%d), 9 level-wise deviation scores, standardised" % len(Z), "results": out,
            "most_stable": best,
            "interpretation_rule": "ARI median >= 0.75 treated as stable; lower values mean the clusters should not be used as phenotypes"}


if __name__ == "__main__":
    res = {"nested_cv_auroc": {}}
    for pos, neg in [("SCI", "Control"), ("CSM", "Control"), ("SCI", "CSM")]:
        r, npos, nneg = nested_cv(pos, neg)
        res["nested_cv_auroc"][f"{pos}_vs_{neg}"] = {"n_pos": npos, "n_neg": nneg, **r}
        print(pos, neg, json.dumps(r))
    res["nested_cv_design"] = "outer 5-fold x 5 repeats, inner 3-fold grid search; normative model refitted on training-fold controls"
    s, sv, Xi, y = shap_by_level()
    res["shap_by_level"] = s
    res["clustering"] = clustering()
    OUT.write_text(json.dumps(res, indent=2))
    np.save(ROOT / "results" / "mri_shap_values.npy", sv)
    print(json.dumps({k: res[k] for k in ["shap_by_level", "clustering"]}, indent=1)[:4000])
