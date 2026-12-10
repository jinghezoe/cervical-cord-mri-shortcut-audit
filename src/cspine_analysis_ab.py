"""Amendment 6, step 3 (a) radiomics and (b) network on CSpineSeg (results/mri_dl_prereg_amendment6.json).

Needs the frozen labels (results/mri_cspineseg/hardware_labels.csv), the matched cohort from
src/cspine_analysis_c.py and the SCT cord masks from src/cspine_cord.py.

Steps
  precision : expected 95% CI half-width at AUROC 0.65 from the class counts (Hanley-McNeil), before modelling
  rows      : hardware rows (reader A extent +- one median vertebral body plus disc height) and pseudo rows
  extract   : PyRadiomics T2 features in the cord mask, with and without the hardware rows
  rad       : (a) radiomics, amendment 4 primary pipeline, 5 x 4 grouped CV
  inputs    : (b) network input cache (7 sagittal slices, 1.25 mm, 192 x 128)
  net       : (b) ResNet-18, main protocol hyperparameters, same folds
  analyse   : AUROC, bootstrap CIs, paired contrasts, rule inputs -> results/mri_cspineseg/analysis_ab.json

Usage: python src/cspine_analysis_ab.py <step> [cohort ...]
"""
from pathlib import Path
import hashlib, json, logging, sys, time, warnings
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cspine_review import load_canon, img_path, seg_path  # noqa: E402
from cspine_cord import mask_path  # noqa: E402
from cspine_analysis_c import cohort as label_cohort  # noqa: E402

OUT = ROOT / "results" / "mri_cspineseg"
DL_DIR = ROOT / "data" / "derived" / "cspineseg_dl"
PARAMS = ROOT / "results" / "mri_radiomics" / "radiomics_params.yaml"
PARAMS_SHA = "8bb20560537376e125ded8b763695f941fb82aa4d76b55419fa141ca13ba9a93"
CV_SEED, BOOT_SEED, MATCH_SEED, BOOT = 20261112, 20261113, 20261117, 2000
RAD_CONDS = ["rad_all", "rad_shape", "rad_noshape", "rad_nohw"]
NET_CONDS = ["whole_image", "cord_only_const", "mask_only", "whole_hwmasked_const"]
OFFSETS_MM = (-18, -12, -6, 0, 6, 12, 18)
PIX, H, W, Y_POST = 1.25, 192, 128, 56
CORD_DILATE = 2


# ---------------------------------------------------------------- cohorts
def cohorts():
    """Row order follows src/cspine_analysis_c.py so that the folds are those of analysis (c)."""
    d = label_cohort()
    m = pd.read_csv(OUT / "matched_cohort.csv", dtype={"case": str})
    return {"matched": d[d.case.isin(m.case)].reset_index(drop=True),
            "whole": d,
            "whole_uncertain_as_hw": label_cohort(uncertain_as_hw=True)}


def folds(y, groups, r):
    from sklearn.model_selection import StratifiedGroupKFold
    return list(StratifiedGroupKFold(4, shuffle=True, random_state=CV_SEED + r).split(np.zeros(len(y)), y, groups))


# ---------------------------------------------------------------- precision
def precision():
    def hm(a, n1, n0):
        q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
        se = np.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0))
        return round(float(1.96 * se), 3)
    res = {}
    for k, d in cohorts().items():
        n1, n0 = int(d.y.sum()), int((1 - d.y).sum())
        res[k] = {"n_hardware": n1, "n_no_hardware": n0, "half_width_at_0.65": hm(0.65, n1, n0)}
    (OUT / "precision_report.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------- hardware rows
def level_height_mm(lab, zz):
    """Median craniocaudal height of vertebral body components plus median disc component height (mm), measured on
    the mid-sagittal slice of the provided segmentation (3-D components also span the lordotic curve across slices
    and overstate the height of one level)."""
    from cspine_review import mid_slices
    sl = lab[mid_slices(lab)[1]]
    out = []
    for cls in (1, 2):
        cc, n = ndimage.label(sl == cls)
        h = [len(np.flatnonzero((cc == i).any(axis=0))) * zz for i in range(1, n + 1)]
        out.append(float(np.median(h)) if h else np.nan)
    return out[0] + out[1], out[0], out[1]


def rows():
    """Hardware rows as RAS z-index ranges (inclusive). Ruler: mm from the top edge of the montage, which shows
    the whole volume with superior up, so z = (nz - 1) - mm / voxel size."""
    lab = pd.read_csv(OUT / "hardware_labels.csv", dtype={"case": str})
    geo = []
    for _, r in lab.iterrows():
        seg, zm = load_canon(seg_path(r.series_name))
        seg = np.rint(np.asarray(seg)).astype(int)
        zv = np.flatnonzero((seg > 0).any(axis=(0, 1)))
        lh, vb, dh = level_height_mm(seg, zm[2])
        geo.append({"case": r.case, "series_name": r.series_name, "nz": seg.shape[2], "zmm": zm[2],
                    "v_lo": int(zv.min()), "v_hi": int(zv.max()), "level_mm": lh, "vb_mm": vb, "disc_mm": dh})
    g = pd.DataFrame(geo).merge(lab[["case", "category", "top_mm_from_top", "bottom_mm_from_top"]], on="case")
    hw = g.category == "definite_hardware"
    top = g.top_mm_from_top
    bot = g.bottom_mm_from_top.fillna(top)                 # one definite read has no lower end: treated as a point
    g["z_top"] = (g.nz - 1) - top / g.zmm                   # superior end (higher z)
    g["z_bot"] = (g.nz - 1) - bot / g.zmm
    span = (g.v_hi - g.v_lo).clip(lower=1)
    g["rel_top"] = (g.z_top - g.v_lo) / span
    g["rel_bot"] = (g.z_bot - g.v_lo) / span
    rng = np.random.default_rng(MATCH_SEED)
    pool = g.loc[hw, ["rel_top", "rel_bot"]].to_numpy()
    g["source"] = np.where(hw, "reader_A", "pseudo")
    g = g.sort_values("case").reset_index(drop=True)
    for i in np.flatnonzero(g.source.to_numpy() == "pseudo"):
        rt, rb = pool[rng.integers(len(pool))]
        sp = max(g.v_hi[i] - g.v_lo[i], 1)
        g.loc[i, "z_top"] = g.v_lo[i] + rt * sp
        g.loc[i, "z_bot"] = g.v_lo[i] + rb * sp
    ext = g.level_mm / g.zmm
    g["z_hi"] = np.clip(np.ceil(g.z_top + ext), 0, g.nz - 1).astype(int)
    g["z_lo"] = np.clip(np.floor(g.z_bot - ext), 0, g.nz - 1).astype(int)
    g["bottom_missing"] = ((g.category == "definite_hardware") & g.bottom_mm_from_top.isna()).astype(int)
    g.to_csv(OUT / "hw_rows.csv", index=False)
    print(g.groupby("source")[["level_mm", "z_lo", "z_hi"]].describe().T.round(1).to_string())


def hw_rows():
    return pd.read_csv(OUT / "hw_rows.csv", dtype={"case": str}).set_index("series_name")


# ---------------------------------------------------------------- (a) features
def _extract(job):
    import SimpleITK as sitk
    from radiomics import featureextractor
    logging.getLogger("radiomics").setLevel(logging.ERROR)
    sn, z_lo, z_hi = job
    img, zm = load_canon(img_path(sn))
    m, _ = load_canon(mask_path(sn))
    m = np.asarray(m) > 0.5
    im = sitk.GetImageFromArray(np.asarray(img, dtype=np.float32).transpose(2, 1, 0))
    im.SetSpacing(tuple(float(v) for v in zm))
    ex = featureextractor.RadiomicsFeatureExtractor(str(PARAMS))
    out = []
    for key in ("all", "nohw"):
        mk = m.copy()
        if key == "nohw":
            mk[:, :, z_lo:z_hi + 1] = False
        row = {"series_name": sn, "mask": key, "mask_voxels": int(mk.sum())}
        msk = sitk.GetImageFromArray(mk.transpose(2, 1, 0).astype(np.uint8))
        msk.CopyInformation(im)
        try:
            r = ex.execute(im, msk)
            row.update({f"T2__{k}": float(np.real(np.asarray(v).reshape(-1)[0])) for k, v in r.items()
                        if not k.startswith("diagnostics")})
        except Exception as e:                       # recorded and imputed in the fold, not repaired
            row["T2__error"] = str(e)[:200]
        out.append(row)
    return out


def extract(workers=8, limit=None):
    assert hashlib.sha256(PARAMS.read_bytes()).hexdigest() == PARAMS_SHA
    g = hw_rows()
    jobs = [(sn, int(g.z_lo[sn]), int(g.z_hi[sn])) for sn in g.index]
    if limit:
        jobs = jobs[:limit]
    t0 = time.time()
    with Pool(workers) as p:
        res = p.map(_extract, jobs, chunksize=4)
    d = pd.DataFrame([r for rr in res for r in rr])
    path = OUT / ("radiomics_features_test.csv.gz" if limit else "radiomics_features.csv.gz")
    d.to_csv(path, index=False)
    err = d["T2__error"].notna() if "T2__error" in d else pd.Series(False, index=d.index)
    info = {"rows": int(len(d)), "failed": d[err].groupby("mask").size().to_dict(), "minutes": round((time.time() - t0) / 60, 1),
            "n_features": int(sum(c.startswith("T2__") and c != "T2__error" for c in d.columns)), "params_sha256": PARAMS_SHA}
    if not limit:
        (OUT / "radiomics_extract_info.json").write_text(json.dumps(info, indent=1))
    print(info)


def feature_cols(columns, group):
    cols = [c for c in columns if c.startswith("T2__") and c != "T2__error"]
    shape = [c for c in cols if "_shape_" in c]
    nonshape = [c for c in cols if "_shape_" not in c]
    return {"all": shape + nonshape, "nohw": shape + nonshape, "shape": shape, "noshape": nonshape}[group]


def rad(names=("matched", "whole", "whole_uncertain_as_hw")):
    from mri_radiomics_a5 import fit_best, predict
    from mri_radiomics import clean
    feat = pd.read_csv(OUT / "radiomics_features.csv.gz", low_memory=False)
    C = cohorts()
    rows, choice = [], []
    for name in names:
        d = C[name]
        conds = RAD_CONDS if name != "whole_uncertain_as_hw" else ["rad_all"]
        for cond in conds:
            group = cond.split("_", 1)[1]
            f = feat[feat["mask"] == ("nohw" if group == "nohw" else "all")].set_index("series_name")
            X = f.loc[d.series_name, feature_cols(f.columns, group)].to_numpy(float)
            y, g = d.y.to_numpy(), d.case.to_numpy()
            for r in range(5):
                for k, (tr, te) in enumerate(folds(y, g, r)):
                    seed = CV_SEED + 100 * r + k
                    Xtr, Xte = clean(X[tr], X[te])
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        best, m = fit_best(Xtr, y[tr], g[tr], seed)
                    rows += [{"cohort": name, "condition": cond, "repeat": r, "fold": k, "case": g[j], "y": int(y[j]),
                              "logit": float(l)} for j, l in zip(te, predict(m, Xte))]
                    choice.append({"cohort": name, "condition": cond, "repeat": r, "fold": k, "chosen": best})
            print("rad", name, cond, time.strftime("%H:%M"), flush=True)
            pd.DataFrame(rows).to_csv(OUT / "radiomics_oof.csv", index=False)
            pd.DataFrame(choice).to_csv(OUT / "radiomics_choice.csv", index=False)


# ---------------------------------------------------------------- (b) network inputs
def _resample2d(a, zy, zz, order):
    return ndimage.zoom(a.astype(np.float32), (zy / PIX, zz / PIX), order=order)


def _crop(a, y0, z0):
    """a: (y, z) at PIX; rows = z with superior at row 0, cols = y (posterior left -> anterior right), zero padded."""
    out = np.zeros((H, W), np.float32)
    ny, nz = a.shape
    ys, zs = np.arange(y0, y0 + W), np.arange(z0, z0 + H)
    vy, vz = (ys >= 0) & (ys < ny), (zs >= 0) & (zs < nz)
    out[np.ix_(np.flatnonzero(vz), np.flatnonzero(vy))] = a[np.ix_(ys[vy], zs[vz])].T
    return out[::-1]


def _prepare(job):
    sn, z_lo, z_hi = job
    img, zm = load_canon(img_path(sn))
    cord, _ = load_canon(mask_path(sn))
    img = np.asarray(img, np.float32)
    cord = np.asarray(cord) > 0.5
    xs, ys, zs = np.nonzero(cord)
    xc = xs.mean()
    xi = [int(np.clip(round(xc + o / zm[0]), 0, img.shape[0] - 1)) for o in OFFSETS_MM]   # nearest available slice
    yc = ys.mean() * zm[1] / PIX
    zc = (zs.min() + zs.max()) / 2 * zm[2] / PIX
    y0, z0 = int(round(yc)) - Y_POST, int(round(zc)) - H // 2
    ims, cms = [], []
    for x in xi:
        ims.append(_crop(_resample2d(img[x], zm[1], zm[2], 1), y0, z0))
        c = _resample2d(cord[x], zm[1], zm[2], 0) > 0.5
        cms.append(_crop(ndimage.binary_dilation(c, iterations=CORD_DILATE).astype(np.float32), y0, z0) > 0.5)
    im = np.stack(ims)
    lo, hi = np.percentile(im[im > 0], [1, 99.5]) if (im > 0).any() else (0, 1)
    im = np.clip((im - lo) / (hi - lo + 1e-6), 0, 1)
    # hardware rows: z indices z_lo..z_hi -> crop rows (row 0 = most superior)
    zr_lo, zr_hi = (z_lo - 0.5) * zm[2] / PIX, (z_hi + 0.5) * zm[2] / PIX
    zz = np.arange(z0, z0 + H)[::-1]
    hwr = (zz >= zr_lo) & (zz <= zr_hi)
    return im.astype(np.float16), np.stack(cms), hwr


def inputs(workers=6):
    g = hw_rows()
    jobs = [(sn, int(g.z_lo[sn]), int(g.z_hi[sn])) for sn in g.index]
    with Pool(workers) as p:
        res = p.map(_prepare, jobs, chunksize=8)
    DL_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DL_DIR / "inputs.npz", img=np.stack([r[0] for r in res]), cord=np.stack([r[1] for r in res]),
                        hwrows=np.stack([r[2] for r in res]), series=np.array(list(g.index)).astype(str))
    print("inputs", len(res))


def net_inputs(cond, img, cord, hwr):
    if cond == "whole_image":
        return img
    if cond == "cord_only_const":
        return np.where(cord, img, np.float32(0))
    if cond == "mask_only":
        return cord.astype(np.float32)
    if cond == "whole_hwmasked_const":
        x = img.copy()
        x[np.broadcast_to(hwr[:, None, :, None], x.shape)] = 0
        return x
    raise ValueError(cond)


def net(names=("matched", "whole"), conds=tuple(NET_CONDS)):
    import torch
    from mri_dl_train import train, subject_logit, DEV
    z = np.load(DL_DIR / "inputs.npz")
    pos = {s: i for i, s in enumerate(z["series"])}
    cells = DL_DIR / "cells"
    cells.mkdir(parents=True, exist_ok=True)
    C = cohorts()
    for name in names:
        d = C[name]
        ix = np.array([pos[s] for s in d.series_name])
        img = z["img"][ix].astype(np.float32)
        cord, hwr = z["cord"][ix], z["hwrows"][ix]
        y, g = d.y.to_numpy(), d.case.to_numpy()
        for cond in conds:
            x = net_inputs(cond, img, cord, hwr)
            for r in range(5):
                for k, (tr, te) in enumerate(folds(y, g, r)):
                    cell = cells / f"{name}__{cond}__r{r}_f{k}.json"
                    if cell.exists():
                        continue
                    t0 = time.time()
                    model = train(x[tr], y[tr], CV_SEED + 100 * r + k)
                    lg = subject_logit(model, x[te])
                    cell.write_text(json.dumps({"cohort": name, "condition": cond, "repeat": r, "fold": k,
                                                "device": str(DEV), "torch": torch.__version__,
                                                "seconds": round(time.time() - t0, 1),
                                                "pred": [{"case": g[j], "y": int(y[j]), "logit": float(l)}
                                                         for j, l in zip(te, lg)]}))
                    print(f"net {name} {cond} r{r} f{k}: {time.time() - t0:.0f} s", flush=True)
                    del model
                    if DEV.type == "mps":
                        torch.mps.empty_cache()
    rows = []
    for p in sorted(cells.glob("*.json")):
        c = json.loads(p.read_text())
        rows += [{k: c[k] for k in ("cohort", "condition", "repeat", "fold")} | r for r in c["pred"]]
    pd.DataFrame(rows).to_csv(OUT / "network_oof.csv", index=False)


# ---------------------------------------------------------------- analysis
def _ci(b):
    return [round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]


def _block(oof, pairs):
    from sklearn.metrics import roc_auc_score
    res = {}
    for name, d in oof.groupby("cohort"):
        w = d.pivot_table(index="case", columns=["condition", "repeat"], values="logit")
        y = d.groupby("case").y.first().loc[w.index].to_numpy()
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        rng = np.random.default_rng(BOOT_SEED)
        idxs = [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(BOOT)]
        conds = list(dict.fromkeys(w.columns.get_level_values(0)))
        auc = lambda c, i: float(np.mean([roc_auc_score(y[i], w[c][r].to_numpy()[i]) for r in w[c].columns]))
        boots, blk = {}, {}
        for c in conds:
            boots[c] = np.array([auc(c, i) for i in idxs])
            blk[c] = {"auroc": round(auc(c, np.arange(len(y))), 3), "ci95": _ci(boots[c]),
                      "auroc_per_repeat": [round(float(roc_auc_score(y, w[c][r])), 3) for r in w[c].columns]}
        con = {f"{a} minus {b}": {"difference": round(blk[a]["auroc"] - blk[b]["auroc"], 3), "ci95": _ci(boots[a] - boots[b])}
               for a, b in pairs if a in boots and b in boots}
        res[name] = {"n": {"hardware": int(y.sum()), "no_hardware": int((1 - y).sum())}, "discrimination": blk,
                     "paired_contrasts": con}
    return res


def _hit(b, lo_auc, lo_ci):
    return bool(b["auroc"] >= lo_auc and b["ci95"][0] > lo_ci)


def analyse():
    res = {"protocol_sha256": hashlib.sha256((ROOT / "results" / "mri_dl_prereg_amendment6.json").read_bytes()).hexdigest(),
           "labels_sha256": hashlib.sha256((OUT / "hardware_labels.csv").read_bytes()).hexdigest(),
           "precision_report": json.loads((OUT / "precision_report.json").read_text()),
           "cord_masks": None}
    if (OUT / "cord_masks.csv").exists():
        cm = pd.read_csv(OUT / "cord_masks.csv")
        lab = pd.read_csv(OUT / "hardware_labels.csv")[["series_name", "category"]]
        cm = cm.merge(lab, on="series_name")
        res["cord_masks"] = {"n": int(len(cm)), "failures": int(cm.fail.sum()),
                             "failure_rate": round(float(cm.fail.mean()), 4),
                             "by_reason": cm[cm.fail == 1].reason.value_counts().to_dict(),
                             "failure_rate_by_category": cm.groupby("category").fail.agg(["sum", "count"]).to_dict("index")}
    g = hw_rows()
    res["hardware_rows"] = {"definite_with_missing_lower_end": int(g.bottom_missing.sum()),
                            "extension_mm_median": round(float(g.level_mm.median()), 1)}
    if (OUT / "radiomics_oof.csv").exists():
        oof = pd.read_csv(OUT / "radiomics_oof.csv", dtype={"case": str})
        res["a_radiomics"] = _block(oof, [("rad_all", "rad_nohw"), ("rad_all", "rad_noshape")])
        ch = pd.read_csv(OUT / "radiomics_choice.csv")
        res["a_radiomics_learner_choice"] = {f"{a}/{b}": g_.chosen.value_counts().to_dict() for (a, b), g_ in ch.groupby(["cohort", "condition"])}
        res["a_radiomics_extraction"] = json.loads((OUT / "radiomics_extract_info.json").read_text())
    if (OUT / "network_oof.csv").exists():
        oof = pd.read_csv(OUT / "network_oof.csv", dtype={"case": str})
        res["b_network"] = _block(oof, [("whole_image", "whole_hwmasked_const")])
    c = json.loads((OUT / "analysis_c.json").read_text())["metadata_only_model"]
    rules = {}
    n_hw = res["precision_report"]["matched"]["n_hardware"]
    rules["F0"] = n_hw < 40
    rules["limited_power"] = 40 <= n_hw < 80
    rules["M1_whole"] = _hit(c["whole"], 0.70, 0.60)
    rules["M1_matched_ci_excludes_0.5"] = not (c["matched"]["ci95"][0] <= 0.5 <= c["matched"]["ci95"][1])
    if "a_radiomics" in res:
        a = res["a_radiomics"]["matched"]["discrimination"]
        rules["RH1"] = _hit(a["rad_all"], 0.75, 0.60)
        rules["RH2"] = _hit(a["rad_nohw"], 0.75, 0.60)
        rules["RH0"] = a["rad_all"]["ci95"][0] <= 0.5 <= a["rad_all"]["ci95"][1]
        rules["RH0_upper_below_0.65"] = rules["RH0"] and a["rad_all"]["ci95"][1] < 0.65
    if "b_network" in res:
        b = res["b_network"]["matched"]["discrimination"]
        rules["CH1"] = _hit(b["whole_image"], 0.90, 0.80)
        rules["CH2_cord_only_const"] = _hit(b["cord_only_const"], 0.75, 0.60)
        rules["CH2_mask_only"] = _hit(b["mask_only"], 0.75, 0.60)
        rules["CH3"] = _hit(b["whole_hwmasked_const"], 0.75, 0.60)
    res["rules_primary_matched"] = rules
    (OUT / "analysis_ab.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    step, args = sys.argv[1], sys.argv[2:]
    fn = {"precision": precision, "rows": rows, "extract": extract, "rad": rad, "inputs": inputs, "net": net,
          "analyse": analyse}[step]
    if step == "extract" and args:
        fn(limit=int(args[0]))
    elif step in ("rad", "net") and args:
        fn(tuple(args))
    else:
        fn()
