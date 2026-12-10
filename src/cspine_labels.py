"""Freeze the blinded hardware labels and report reader agreement (amendment 6, step 1).

Inputs: the two returned reader files under data/external/cspineseg/review/returned/ and the review key.
Outputs:
  results/mri_cspineseg/hardware_labels.csv   reader A labels keyed by dataset identifiers, with screen criteria
  results/mri_cspineseg/reader_agreement.json Cohen's kappa (three categories; definite vs not), reader B vs reader A
Disagreements are resolved by reader A's read, as prespecified, so the frozen label is reader A's.
"""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
RET = ROOT / "data" / "external" / "cspineseg" / "review" / "returned"
OUT = ROOT / "results" / "mri_cspineseg"
SEED = 20261116
N_BOOT = 2000
CATS = ["definite_hardware", "uncertain", "no_hardware"]


def read(pk):
    d = pd.read_csv(RET / f"review_{pk}_results.csv", encoding="utf-8-sig", dtype=str)
    assert d.code.is_unique and d.category.isin(CATS).all()
    return d


def kappa_ci(a, b, rng):
    k = cohen_kappa_score(a, b, labels=sorted(set(a) | set(b)))
    n, boots = len(a), []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if len(set(a[i]) | set(b[i])) > 1:
            boots.append(cohen_kappa_score(a[i], b[i], labels=sorted(set(a) | set(b))))
    return {"kappa": round(float(k), 3), "ci95_bootstrap": [round(float(np.percentile(boots, q)), 3) for q in (2.5, 97.5)]}


def main():
    key = pd.read_csv(OUT / "review_key.csv", dtype=str)
    scr = pd.read_csv(OUT / "screen_all.csv", dtype=str)[["case", "series_name", "S0", "S1_tall", "S1_nodisc", "S1", "S2", "flag"]]
    A, B = read("A"), read("B")
    assert set(A.code) == set(key.code_A.dropna()) and set(B.code) == set(key.code_B.dropna())

    lab = key[["case", "series_name", "code_A", "code_B"]].merge(
        A.drop(columns="package").rename(columns={"code": "code_A"}), on="code_A", how="left")
    lab = scr.merge(lab, on=["case", "series_name"], how="inner")
    assert len(lab) == len(A)
    lab = lab.rename(columns={"top_mm": "top_mm_from_top", "bottom_mm": "bottom_mm_from_top"})
    cols = ["case", "series_name", "S0", "S1_tall", "S1_nodisc", "S1", "S2", "flag",
            "category", "location", "top_mm_from_top", "bottom_mm_from_top", "note"]
    lab = lab.sort_values("case")[cols]
    lab.to_csv(OUT / "hardware_labels.csv", index=False)

    pair = key.dropna(subset=["code_B"]).merge(A[["code", "category", "location"]].rename(
        columns={"code": "code_A", "category": "cat_A", "location": "loc_A"}), on="code_A").merge(
        B[["code", "category", "location"]].rename(columns={"code": "code_B", "category": "cat_B", "location": "loc_B"}),
        on="code_B")
    a, b = pair.cat_A.to_numpy(), pair.cat_B.to_numpy()
    rng = np.random.default_rng(SEED)
    both_def = pair[(pair.cat_A == "definite_hardware") & (pair.cat_B == "definite_hardware")]
    res = {
        "n_reader_A": len(A), "n_agreement_subset": len(pair),
        "reader_A_counts": A.category.value_counts().reindex(CATS, fill_value=0).to_dict(),
        "reader_B_counts": B.category.value_counts().reindex(CATS, fill_value=0).to_dict(),
        "reader_A_counts_in_subset": pair.cat_A.value_counts().reindex(CATS, fill_value=0).to_dict(),
        "confusion_A_rows_B_cols": pd.crosstab(pair.cat_A, pair.cat_B).reindex(index=CATS, columns=CATS, fill_value=0).to_dict("index"),
        "percent_agreement_three": round(float((a == b).mean()), 3),
        "kappa_three_categories": kappa_ci(a, b, rng),
        "kappa_definite_vs_not": kappa_ci((a == "definite_hardware").astype(int), (b == "definite_hardware").astype(int), rng),
        "location_agreement_when_both_definite": {"n": len(both_def),
                                                  "same_location": int((both_def.loc_A.fillna("") == both_def.loc_B.fillna("")).sum())},
        "definite_missing_location_A": int(((A.category == "definite_hardware") & A.location.isna()).sum()),
        "ci_method": f"percentile bootstrap over patients, {N_BOOT} resamples, seed {SEED}",
        "resolution": "disagreements resolved by reader A's read (prespecified); frozen label = reader A",
        "inputs_sha256": {f"review_{p}_results.csv": hashlib.sha256((RET / f"review_{p}_results.csv").read_bytes()).hexdigest() for p in "AB"},
    }
    json.dump(res, open(OUT / "reader_agreement.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in ["reader_A_counts", "reader_B_counts", "percent_agreement_three",
                                         "kappa_three_categories", "kappa_definite_vs_not", "confusion_A_rows_B_cols"]}, indent=1))
    print("hardware_labels.csv sha256", hashlib.sha256((OUT / "hardware_labels.csv").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
