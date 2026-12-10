"""Amendment 8 (results/mri_dl_prereg_amendment8.json).

Part A, matched CSpineSeg cohort with matched sets kept together:
  cv_meta    metadata-only model, folds grouped by matched set -> results/mri_cspineseg/metadata_oof_setgrouped.csv
  cv_rad     radiomics (four conditions), folds grouped by matched set -> results/mri_cspineseg/radiomics_oof_setgrouped.csv
  analyse_a  pooled and within-fold AUROC, set-bootstrap CIs, rules MA1-MA5 -> results/mri_cspineseg/amendment8_partA.json
Part B, blinded quality review of the dataset and re-segmentation cord masks (primary dataset):
  qc_build   reading images, random codes, reader packages -> data/mri_qc/review/qc_A.zip, qc_B.zip; results/mri_dl/qc_key.csv
  qc_analyse reader scores, rules SQ1-SQ3 -> results/mri_dl/amendment8_partB.json
"""
from pathlib import Path
import hashlib, json, sys, time, warnings
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CS = ROOT / "results" / "mri_cspineseg"
DL = ROOT / "results" / "mri_dl"
AMEND = ROOT / "results" / "mri_dl_prereg_amendment8.json"
CV_SEED, BOOT_SEED, QC_SEED, QC_BOOT_SEED, BOOT = 20261112, 20261113, 20261118, 20261118, 2000
QC_DIR = ROOT / "data" / "mri_qc" / "review"


# ---------------------------------------------------------------- part A
def matched():
    from cspine_analysis_ab import cohorts
    d = cohorts()["matched"]
    sets = pd.read_csv(CS / "matched_cohort.csv", dtype={"case": str})[["case", "set"]]
    return d.merge(sets, on="case", how="left", validate="1:1")


def set_folds(y, sets, r):
    from sklearn.model_selection import StratifiedGroupKFold
    return list(StratifiedGroupKFold(4, shuffle=True, random_state=CV_SEED + r).split(np.zeros(len(y)), y, sets))


def cv_meta():
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from cspine_analysis_c import FEATS
    d = matched()
    X, y, g, s = d[FEATS].to_numpy(float), d.y.to_numpy(), d.case.to_numpy(), d.set.to_numpy()
    rows = []
    for r in range(5):
        for k, (tr, te) in enumerate(set_folds(y, s, r)):
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(X[tr], y[tr])
            rows += [{"cohort": "matched", "condition": "metadata", "repeat": r, "fold": k, "case": g[j],
                      "y": int(y[j]), "logit": float(l)} for j, l in zip(te, m.decision_function(X[te]))]
    pd.DataFrame(rows).to_csv(CS / "metadata_oof_setgrouped.csv", index=False)
    print("cv_meta done", len(rows))


def cv_rad():
    from mri_radiomics_a5 import fit_best, predict
    from mri_radiomics import clean
    from cspine_analysis_ab import RAD_CONDS, feature_cols
    feat = pd.read_csv(CS / "radiomics_features.csv.gz", low_memory=False)
    d = matched()
    y, g, s = d.y.to_numpy(), d.case.to_numpy(), d.set.to_numpy()
    rows, choice = [], []
    for cond in RAD_CONDS:
        group = cond.split("_", 1)[1]
        f = feat[feat["mask"] == ("nohw" if group == "nohw" else "all")].set_index("series_name")
        X = f.loc[d.series_name, feature_cols(f.columns, group)].to_numpy(float)
        for r in range(5):
            for k, (tr, te) in enumerate(set_folds(y, s, r)):
                seed = CV_SEED + 100 * r + k
                Xtr, Xte = clean(X[tr], X[te])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    best, m = fit_best(Xtr, y[tr], s[tr], seed)
                rows += [{"cohort": "matched", "condition": cond, "repeat": r, "fold": k, "case": g[j], "y": int(y[j]),
                          "logit": float(l)} for j, l in zip(te, predict(m, Xte))]
                choice.append({"condition": cond, "repeat": r, "fold": k, "chosen": best})
        print("cv_rad", cond, time.strftime("%H:%M"), flush=True)
        pd.DataFrame(rows).to_csv(CS / "radiomics_oof_setgrouped.csv", index=False)
    pd.DataFrame(choice).to_csv(CS / "radiomics_choice_setgrouped.csv", index=False)


def _ci(b):
    return [round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]


def summarise(oof, sets):
    """oof: one condition, columns repeat, fold, case, y, logit. sets: Series case -> matched set id."""
    from sklearn.metrics import roc_auc_score
    w = oof.pivot_table(index="case", columns="repeat", values="logit")
    y = oof.groupby("case").y.first().loc[w.index].to_numpy()
    pooled = float(np.mean([roc_auc_score(y, w[r]) for r in w.columns]))
    within = float(np.mean([np.mean([roc_auc_score(f.y, f.logit) for _, f in rr.groupby("fold")])
                            for _, rr in oof.groupby("repeat")]))
    sid = sets.loc[w.index].to_numpy()
    uniq = np.unique(sid)
    members = {u: np.flatnonzero(sid == u) for u in uniq}
    rng = np.random.default_rng(BOOT_SEED)
    W = w.to_numpy()
    b = []
    for _ in range(BOOT):
        idx = np.concatenate([members[u] for u in rng.choice(uniq, len(uniq))])
        b.append(np.mean([roc_auc_score(y[idx], W[idx, r]) for r in range(W.shape[1])]))
    return {"pooled_auroc": round(pooled, 3), "within_fold_auroc": round(within, 3),
            "pooled_minus_within": round(pooled - within, 3), "set_bootstrap_ci95": _ci(np.array(b))}


def analyse_a():
    sets = pd.read_csv(CS / "matched_cohort.csv", dtype={"case": str}).set_index("case").set
    ab = json.loads((CS / "analysis_ab.json").read_text())
    c = json.loads((CS / "analysis_c.json").read_text())["metadata_only_model"]["matched"]
    res = {"protocol": {"file": str(AMEND.relative_to(ROOT)), "sha256": hashlib.sha256(AMEND.read_bytes()).hexdigest()}}
    mo = pd.read_csv(CS / "metadata_oof.csv", dtype={"case": str})
    mo = mo[mo.cohort == "matched"]
    ms = pd.read_csv(CS / "metadata_oof_setgrouped.csv", dtype={"case": str})
    res["metadata"] = {"original": {**summarise(mo, sets), "registered_ci95": c["ci95"]},
                       "set_grouped": summarise(ms, sets)}
    ro = pd.read_csv(CS / "radiomics_oof.csv", dtype={"case": str})
    ro = ro[ro.cohort == "matched"]
    rs = pd.read_csv(CS / "radiomics_oof_setgrouped.csv", dtype={"case": str})
    res["radiomics"] = {}
    for cond in ["rad_all", "rad_shape", "rad_noshape", "rad_nohw"]:
        reg = ab["a_radiomics"]["matched"]["discrimination"][cond]
        res["radiomics"][cond] = {"original": {**summarise(ro[ro.condition == cond], sets), "registered_ci95": reg["ci95"]},
                                  "set_grouped": summarise(rs[rs.condition == cond], sets)}
    no = pd.read_csv(CS / "network_oof.csv", dtype={"case": str})
    no = no[no.cohort == "matched"]
    res["network_original_folds"] = {}
    for cond in ["whole_image", "whole_hwmasked_const", "cord_only_const", "mask_only"]:
        reg = ab["b_network"]["matched"]["discrimination"][cond]
        res["network_original_folds"][cond] = {**summarise(no[no.condition == cond], sets), "registered_ci95": reg["ci95"]}
    width = lambda ci: ci[1] - ci[0]
    meta_sg = res["metadata"]["set_grouped"]
    ra, rn = res["radiomics"]["rad_all"], res["radiomics"]["rad_nohw"]
    ma2 = {k: round(v["set_grouped"]["pooled_auroc"] - v["original"]["pooled_auroc"], 3) for k, v in (("rad_all", ra), ("rad_nohw", rn))}
    res["rules"] = {
        "MA1_metadata_ci_includes_0.5": bool(meta_sg["set_bootstrap_ci95"][0] <= 0.5 <= meta_sg["set_bootstrap_ci95"][1]),
        "MA2_set_minus_original": ma2,
        "MA2_triggered": {k: bool(abs(v) >= 0.03) for k, v in ma2.items()},
        "MA2_thresholds_on_set_grouped_rad_all": {
            "auroc_ge_0.75_and_lower_gt_0.60": bool(ra["set_grouped"]["pooled_auroc"] >= 0.75 and ra["set_grouped"]["set_bootstrap_ci95"][0] > 0.60),
            "ci_includes_0.5": bool(ra["set_grouped"]["set_bootstrap_ci95"][0] <= 0.5 <= ra["set_grouped"]["set_bootstrap_ci95"][1])},
        "MA3_pooled_minus_within_ge_0.03": {
            "rad_all_original": bool(ra["original"]["pooled_minus_within"] >= 0.03),
            "rad_all_set_grouped": bool(ra["set_grouped"]["pooled_minus_within"] >= 0.03),
            "network_whole_image": bool(res["network_original_folds"]["whole_image"]["pooled_minus_within"] >= 0.03)},
        "MA4_ci_width_change_gt_20pct": {
            "rad_all": bool(abs(width(ra["original"]["set_bootstrap_ci95"]) / width(ra["original"]["registered_ci95"]) - 1) > 0.2),
            "network_whole_image": bool(abs(width(res["network_original_folds"]["whole_image"]["set_bootstrap_ci95"])
                                            / width(res["network_original_folds"]["whole_image"]["registered_ci95"]) - 1) > 0.2)},
        "MA5_flag_network": bool(abs(ma2["rad_all"]) >= 0.03),
    }
    ch = pd.read_csv(CS / "radiomics_choice_setgrouped.csv")
    res["radiomics_learner_choice_set_grouped"] = {k: g.chosen.value_counts().to_dict() for k, g in ch.groupby("condition")}
    (CS / "amendment8_partA.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------- part B
def qc_subjects():
    import mri_phenotype as ph
    lv = pd.read_csv(ROOT / "results" / "mri_level_features.csv")
    keep = set(lv.subject) - set(lv[lv.level > 19].subject)
    out = []
    for folder_name, group in ph.GROUPS.items():
        for folder in sorted((ph.DATA / folder_name).iterdir()):
            sid = f"{group}_{folder.name.split('_')[0]}"
            if sid in keep:
                out.append((sid, group, folder))
    return out


def qc_image(t2, mask, xs, crop, path, up=3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import ndimage
    y0, y1, z0, z1 = crop
    view = lambda a: a[y0:y1, z0:z1].T[::-1, ::-1]           # rows superior -> inferior, cols anterior -> posterior
    sl = [view(t2[x]) for x in xs]
    lo, hi = np.percentile(np.concatenate([v.ravel() for v in sl]), [1, 99.5])
    panels = [(sl[1], None)] + [(sl[k], view(mask[x])) for k, x in enumerate(xs)]
    h, w = sl[0].shape
    fig, axs = plt.subplots(1, 4, figsize=(4 * w * up / 100 + 0.4, h * up / 100 + 0.6), dpi=100)
    for ax, (im, m) in zip(axs, panels):
        ax.imshow(ndimage.zoom(im, up, order=1), cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear")
        if m is not None and m.any():
            ax.contour(ndimage.zoom(m.astype(float), up, order=1), levels=[0.5], colors=["#FFD400"], linewidths=0.9)
        ax.set_xticks([]); ax.set_yticks([])
    for ax, t in zip(axs, ["centre, no outline", "-2.4 mm", "centre", "+2.4 mm"]):
        ax.set_title(t, fontsize=8)
    fig.tight_layout(pad=0.6)
    fig.savefig(path)
    plt.close(fig)


def qc_build():
    import shutil, zipfile
    import nibabel as nib
    import mri_phenotype as ph
    from mri_dl_reseg import seg_path
    rng = np.random.default_rng(QC_SEED)
    subs = qc_subjects()
    codes = rng.choice(np.arange(1000, 10000), 2 * len(subs), replace=False)
    key, k = [], 0
    img_dir = QC_DIR / "_img"
    img_dir.mkdir(parents=True, exist_ok=True)
    for sid, group, folder in subs:
        s = ph.load_subject(folder)
        t2, ds = s["t2"], s["seg"]
        rs = np.asarray(nib.load(seg_path(sid)).dataobj) > 0.5
        u = ds | rs
        xc = int(np.argmax(u.sum(axis=(1, 2))))
        xs = [max(xc - 2, 0), xc, min(xc + 2, t2.shape[0] - 1)]
        yy, zz = np.flatnonzero(u.any(axis=(0, 2))), np.flatnonzero(u.any(axis=(0, 1)))
        crop = (max(yy[0] - 20, 0), min(yy[-1] + 21, t2.shape[1]), max(zz[0] - 10, 0), min(zz[-1] + 11, t2.shape[2]))
        for mname, m in [("dataset", ds), ("reseg", rs)]:
            code = f"Q{codes[k]}"
            k += 1
            qc_image(t2, m, xs, crop, img_dir / f"{code}.png")
            key.append({"code": code, "subject": sid, "group": group, "mask": mname})
    key = pd.DataFrame(key)
    key.to_csv(DL / "qc_key.csv", index=False)
    src = (ROOT / "src" / "mri_qc_form.html").read_text()
    cover = (ROOT / "src" / "mri_qc_cover.html").read_text()
    start = ("1. Unzip the folder first; do not open files from inside the zip. / 请先解压，不要在压缩包内直接打开。\r\n"
             "2. Double-click index.html in the unzipped folder. / 双击解压后文件夹中的 index.html。\r\n"
             "3. Use Microsoft Edge or Google Chrome. / 请使用 Edge 或 Chrome 浏览器。\r\n")
    for pk, seed in (("A", QC_SEED + 1), ("B", QC_SEED + 2)):
        order = key.code.to_numpy()[np.random.default_rng(seed).permutation(len(key))].tolist()
        d = QC_DIR / f"qc_{pk}"
        (d / "img").mkdir(parents=True, exist_ok=True)
        for c in order:
            shutil.copy2(img_dir / f"{c}.png", d / "img" / f"{c}.png")
        (d / "index.html").write_text(src.replace("__CODES__", json.dumps(order)).replace("__PKG__", pk), encoding="utf-8")
        (d / "cover.html").write_text(cover.replace("__PKG__", pk).replace("__N__", str(len(order))), encoding="utf-8")
        (d / "START_HERE.txt").write_text(start, encoding="utf-8-sig", newline="")
        files = sorted(f for f in d.rglob("*") if f.is_file())
        with zipfile.ZipFile(QC_DIR / f"qc_{pk}.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for f in files:
                z.write(f, f.relative_to(QC_DIR).as_posix())
    print("qc_build", len(key), "images")


def qc_analyse():
    from sklearn.metrics import cohen_kappa_score
    key = pd.read_csv(DL / "qc_key.csv")
    ret = ROOT / "data" / "mri_qc" / "returned"
    files = {"A": sorted(ret.glob("qc_A_results_*.csv"))[-1], "B": sorted(ret.glob("qc_B_results_*.csv"))[-1]}
    R = {}
    for pk, f in files.items():
        d = pd.read_csv(f, dtype=str, encoding="utf-8-sig").fillna("")
        assert len(d) == len(key) and set(d.code) == set(key.code) and (d.score != "").all(), pk
        d["score"] = d.score.astype(int)
        for fl in ("outside", "misses", "jagged", "hardware"):
            d[fl] = d["flags"].str.split(";").apply(lambda x, fl=fl: fl in x).astype(int)
        R[pk] = d.set_index("code")
    m = key.set_index("code").copy()
    for pk in R:
        m[f"score_{pk}"] = R[pk].loc[m.index, "score"]
        for fl in ("outside", "misses", "jagged", "hardware"):
            m[f"{fl}_{pk}"] = R[pk].loc[m.index, fl]
    m["score"] = (m.score_A + m.score_B) / 2
    for fl in ("outside", "misses", "jagged", "hardware"):
        m[f"{fl}_any"] = ((m[f"{fl}_A"] + m[f"{fl}_B"]) > 0).astype(int)
    hw = pd.read_csv(ROOT / "results" / "mri_hardware_levels.csv").groupby("subject").subject_has_hardware.max()
    m["hardware"] = m.subject.map(hw).fillna(0).astype(int)
    m = m.reset_index()
    m.to_csv(DL / "qc_scores_merged.csv", index=False)
    w = m.pivot_table(index=["subject", "group", "hardware"], columns="mask", values="score").reset_index()
    w["diff"] = w.reseg - w.dataset
    res = {"protocol": {"file": str(AMEND.relative_to(ROOT)), "sha256": hashlib.sha256(AMEND.read_bytes()).hexdigest()},
           "inputs_sha256": {pk: hashlib.sha256(f.read_bytes()).hexdigest() for pk, f in files.items()}}
    res["agreement"] = {"weighted_kappa_quadratic": round(float(cohen_kappa_score(m.score_A, m.score_B, weights="quadratic")), 3),
                        "exact_score_agreement": round(float((m.score_A == m.score_B).mean()), 3),
                        "flag_percent_agreement": {fl: round(float((m[f"{fl}_A"] == m[f"{fl}_B"]).mean()), 3)
                                                   for fl in ("outside", "misses", "jagged", "hardware")}}
    res["score_distribution"] = {pk: m[f"score_{pk}"].value_counts().sort_index().to_dict() for pk in ("A", "B")}
    desc = {}
    for (g, mk), d in m.groupby(["group", "mask"]):
        desc[f"{g}/{mk}"] = {"n": int(len(d)), "mean_score": round(float(d.score.mean()), 3),
                             "share_mean_score_le_2": round(float((d.score <= 2).mean()), 3),
                             **{f"share_{fl}_any": round(float(d[f"{fl}_any"].mean()), 3) for fl in ("outside", "misses", "jagged", "hardware")}}
    res["by_group_and_mask"] = desc
    res["by_hardware_and_mask"] = {f"hardware={h}/{mk}": {"n": int(len(d)), "mean_score": round(float(d.score.mean()), 3)}
                                   for (h, mk), d in m.groupby(["hardware", "mask"])}
    res["low_scores"] = m[m.score <= 2.5][["subject", "group", "hardware", "mask", "score_A", "score_B", "flags_dummy" if False else "misses_any", "jagged_any"]].to_dict("records")
    sci = w[w.group == "SCI"]
    rng = np.random.default_rng(QC_BOOT_SEED)
    b = [sci["diff"].to_numpy()[rng.integers(0, len(sci), len(sci))].mean() for _ in range(BOOT)]
    ci = _ci(np.array(b))
    jag = {g: float(m[(m.group == g) & (m["mask"] == "dataset")].jagged_any.mean()) for g in ("SCI", "CSM", "Control")}
    res["sci_reseg_minus_dataset"] = {"mean": round(float(sci["diff"].mean()), 3), "ci95": ci,
                                      "per_subject": sci[["subject", "dataset", "reseg", "diff"]].round(2).to_dict("records")}
    res["dataset_mask_jagged_share_any_reader"] = {k: round(v, 3) for k, v in jag.items()}
    for g in ("CSM", "Control"):
        gg = w[w.group == g]
        res[f"{g}_reseg_minus_dataset_mean"] = round(float(gg["diff"].mean()), 3)
    sq1 = bool(sci["diff"].mean() <= -0.5 and ci[1] < 0)
    sq2 = bool(sci["diff"].mean() >= 0 and ci[0] > -0.25 and jag["SCI"] - jag["CSM"] >= 0.20)
    res["rules"] = {"SQ1_reseg_worse_in_SCI": sq1, "SQ2_supports_pipeline_attribution": sq2, "SQ3_inconclusive": bool(not sq1 and not sq2)}
    rs = pd.read_csv(DL / "reseg_per_subject.csv")
    res["amendment3_dice_failures"] = rs[rs.failure].subject.tolist()
    (DL / "amendment8_partB.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {"cv_meta": cv_meta, "cv_rad": cv_rad, "analyse_a": analyse_a, "qc_build": qc_build, "qc_analyse": qc_analyse}[sys.argv[1]]()
