"""Amendment 6, step 3 (c): acquisition and demographic differences between hardware and no-hardware patients,
and the 1:2 matched cohort used by analyses (a) and (b).

Needs only the frozen labels (results/mri_cspineseg/hardware_labels.csv) and the series metadata; no image is read.
Outputs: results/mri_cspineseg/matched_cohort.csv, metadata_oof.csv, analysis_c.json
"""
from pathlib import Path
import hashlib, json, sys, warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mri_dl_analyse import boot_indices, ci, auc_mean  # noqa: E402

OUT = ROOT / "results" / "mri_cspineseg"
CV_SEED, BOOT_SEED, MATCH_SEED = 20261112, 20261113, 20261117
FEATS = ["age", "male", "siemens", "field_3T"]


def cohort(uncertain_as_hw=False):
    lab = pd.read_csv(OUT / "hardware_labels.csv", dtype={"case": str})
    scr = pd.read_csv(OUT / "screen_all.csv", dtype={"case": str})[["case", "age_at_imaging", "sex", "manufacturer_std", "field_T"]]
    d = lab.merge(scr, on="case", validate="1:1")
    if uncertain_as_hw:
        d["y"] = (d.category != "no_hardware").astype(int)
    else:
        d = d[d.category != "uncertain"].copy()
        d["y"] = (d.category == "definite_hardware").astype(int)
    d["age"] = d.age_at_imaging
    d["male"] = (d.sex == "Male").astype(int)
    d["siemens"] = (d.manufacturer_std == "SIEMENS").astype(int)
    d["field_3T"] = (d.field_T.round(1) >= 2.9).astype(int)
    return d.reset_index(drop=True)


def describe(d):
    hw, no = d[d.y == 1], d[d.y == 0]
    out = {"n": {"hardware": len(hw), "no_hardware": len(no)},
           "age_median_iqr": {k: [float(g.age.median()), float(g.age.quantile(.25)), float(g.age.quantile(.75))]
                              for k, g in [("hardware", hw), ("no_hardware", no)]},
           "age_missing": {"hardware": int(hw.age.isna().sum()), "no_hardware": int(no.age.isna().sum())},
           "age_mannwhitney_p": float(stats.mannwhitneyu(hw.age.dropna(), no.age.dropna()).pvalue)}
    for v in ["male", "siemens", "field_3T"]:
        t = pd.crosstab(d.y, d[v]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        out[v] = {"share_hardware": round(float(hw[v].mean()), 3), "share_no_hardware": round(float(no[v].mean()), 3),
                  "fisher_p": float(stats.fisher_exact(t.to_numpy())[1])}
    return out


def multivariable(d):
    c = d.dropna(subset=["age"]).copy()
    c["age_per10"] = c.age / 10
    X = sm.add_constant(c[["age_per10", "male", "siemens", "field_3T"]].astype(float))
    m = sm.Logit(c.y, X).fit(disp=0)
    ci_ = m.conf_int()
    return {"n": int(len(c)), "n_hardware": int(c.y.sum()),
            "odds_ratios": {k: {"or": round(float(np.exp(m.params[k])), 3),
                                "ci95": [round(float(np.exp(ci_.loc[k, 0])), 3), round(float(np.exp(ci_.loc[k, 1])), 3)],
                                "p": float(m.pvalues[k])} for k in ["age_per10", "male", "siemens", "field_3T"]},
            "coding": "age per 10 years; male vs female; Siemens vs GE; 3 T vs 1.5 T; complete cases for age"}


def match(d):
    """1:2 greedy matching without replacement (protocol step 3, matched_cohort)."""
    rng = np.random.default_rng(MATCH_SEED)
    hw = d[d.y == 1].sample(frac=1, random_state=int(rng.integers(2**31 - 1)))
    pool = d[(d.y == 0) & d.age.notna()].copy()
    used, sets, stage_of = set(), {}, {}
    stages = [("exact_age5", 5, True), ("exact_age10", 10, True), ("no_manufacturer_age10", 10, False)]
    for stage, tol, exact_man in stages:
        for _, h in hw.iterrows():
            if h.case in sets or pd.isna(h.age):
                continue
            c = pool[~pool.case.isin(used) & (pool.male == h.male) & (pool.field_3T == h.field_3T)
                     & ((pool.age - h.age).abs() <= tol)]
            if exact_man:
                c = c[c.siemens == h.siemens]
            if len(c) < 2:
                continue
            pick = c.assign(diff=(c.age - h.age).abs()).sort_values(["diff", "case"]).case.iloc[:2].tolist()
            used.update(pick)
            sets[h.case] = pick
            stage_of[h.case] = stage
    rows = []
    for k, (h, ctl) in enumerate(sets.items()):
        rows.append({"case": h, "y": 1, "set": k, "stage": stage_of[h]})
        rows += [{"case": c, "y": 0, "set": k, "stage": stage_of[h]} for c in ctl]
    m = pd.DataFrame(rows)
    info = {"hardware_total": int(len(hw)), "matched_sets": len(sets),
            "by_stage": pd.Series(stage_of).value_counts().to_dict(),
            "dropped_missing_age": int(hw.age.isna().sum()),
            "dropped_no_match": int(len(hw) - len(sets) - hw.age.isna().sum())}
    return m, info


def cv_metadata(d, label):
    X, y, g = d[FEATS].to_numpy(float), d.y.to_numpy(), d.case.to_numpy()
    rows = []
    for r in range(5):
        for f, (tr, te) in enumerate(StratifiedGroupKFold(4, shuffle=True, random_state=CV_SEED + r).split(X, y, g)):
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(X[tr], y[tr])
            rows += [{"cohort": label, "repeat": r, "fold": f, "case": g[j], "y": int(y[j]), "logit": float(l)}
                     for j, l in zip(te, m.decision_function(X[te]))]
    return pd.DataFrame(rows)


def auroc(oof):
    w = oof.pivot_table(index="case", columns="repeat", values="logit")
    y = oof.groupby("case").y.first().loc[w.index].to_numpy()
    rng = np.random.default_rng(BOOT_SEED)
    b = np.array([auc_mean(w, y, i) for i in boot_indices(y, rng)])
    return {"auroc": round(auc_mean(w, y), 3), "ci95": [round(v, 3) for v in ci(b)],
            "n": {"positive": int(y.sum()), "negative": int((1 - y).sum())}}


def main():
    d = cohort()
    m, minfo = match(d)
    m.merge(d[["case", "series_name"]], on="case").to_csv(OUT / "matched_cohort.csv", index=False)
    dm = d[d.case.isin(m.case)]
    ds = cohort(uncertain_as_hw=True)
    oof = pd.concat([cv_metadata(d, "whole"), cv_metadata(dm, "matched"), cv_metadata(ds, "whole_uncertain_as_hw")])
    oof.to_csv(OUT / "metadata_oof.csv", index=False)
    lab_sha = hashlib.sha256((OUT / "hardware_labels.csv").read_bytes()).hexdigest()
    res = {"labels_sha256": lab_sha,
           "primary_definition": "definite hardware vs no hardware, uncertain excluded",
           "whole_cohort": {"univariable": describe(d), "multivariable_logistic": multivariable(d)},
           "sensitivity_uncertain_as_hardware": {"univariable": describe(ds), "multivariable_logistic": multivariable(ds)},
           "matching": minfo, "matched_cohort_univariable": describe(dm),
           "metadata_only_model": {"learner": "L2 logistic regression C=0.1, balanced weights, median imputation, standardisation; "
                                              "features age, sex, manufacturer, field strength; folds of (a)",
                                   **{k: auroc(g) for k, g in oof.groupby("cohort")}}}
    json.dump(res, open(OUT / "analysis_c.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
