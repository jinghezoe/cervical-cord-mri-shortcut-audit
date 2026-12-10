"""Hardware screen and blinded review set for the external check (amendment 6: results/mri_dl_prereg_amendment6.json).

Steps (CLI argument):
  select   one series per patient -> results/mri_cspineseg/cohort_series.csv
  s0       metadata keyword screen
  s1       fusion pattern screen on the provided vertebra/disc segmentation
  s2       signal-void screen on the T2 images (needs the NIfTI images)
  sample   review set (all flagged + 300 random unflagged), shuffled codes, agreement subset
  montage  de-identified montages for the review set and the re-read subset
  examples guide montages from the main dataset (outside both review sets)
  package  copy guide, cover sheet and form into both packages
  all      every step in order

Two offline reader packages are written to data/external/cspineseg/review/review_A (full review set) and review_B
(agreement subset, independent order); local only, MIDRC data use agreement. Packages contain no dataset identifiers.
The key linking review codes to dataset identifiers is results/mri_cspineseg/review_key.csv and is never shown to the reader.
"""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
import nibabel as nib
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external" / "cspineseg"
IMG_DIR = ROOT / "data" / "external" / "cspineseg_nifti"      # images extracted from DukeCSpineSeg_annotation.zip
REV = EXT / "review"
OUT = ROOT / "results" / "mri_cspineseg"
SEED_REVIEW = 20261116
N_UNFLAGGED = 300
AGREE_FRAC = 0.20
KEYWORDS = ["MAVRIC", "SEMAC", "WARP", "MARS", "O-MAR", "METAL"]
DISPLAY_MM = 0.8          # isotropic display pixel size of the montages
VERT, DISC = 1, 2         # label values in the provided segmentation (1 vertebral body, 2 disc)


def tsv(name):
    return pd.read_csv(EXT / "structured" / f"{name}_RSNA_20250321.tsv", sep="\t", low_memory=False)


# ---------------------------------------------------------------- select
def select():
    ann = tsv("annotation_file")
    img = ann[~ann.file_name.str.endswith("_SEG.nii.gz")].copy()
    img["series_name"] = img.file_name.str.replace(".nii.gz", "", regex=False)
    img["case"] = img["cases.submitter_id"]
    img["study_id"] = img["imaging_studies.submitter_id"]
    img["series_uid"] = img["mr_series_files.submitter_id"]
    st = tsv("imaging_study").rename(columns={"submitter_id": "study_id"})
    se = tsv("mr_series").drop(columns=["submitter_id"])
    ca = tsv("case").rename(columns={"submitter_id": "case"})
    d = (img[["case", "study_id", "series_uid", "series_name"]]
         .merge(st[["study_id", "days_to_study", "age_at_imaging"]], on="study_id", how="left")
         .merge(se[["series_uid", "magnetic_field_strength", "manufacturer", "manufacturer_model_name",
                    "series_description", "scan_options", "sequence_name", "sequence_variant"]], on="series_uid", how="left")
         .merge(ca[["case", "sex"]], on="case", how="left"))
    # earliest study (days_to_study, then the numeric trailing component of the study identifier), then lowest series number
    d["study_num"] = d.study_id.str.rsplit(".", n=1).str[-1].astype(int)
    d["series_num"] = d.series_name.str.extract(r"Series-(\d+)$")[0].astype(int)
    d = d.sort_values(["case", "days_to_study", "study_num", "series_num"]).groupby("case", as_index=False).first()
    d["manufacturer_std"] = d.manufacturer.str.upper().str.split().str[0]
    d["field_T"] = np.where(d.magnetic_field_strength.astype(float) >= 2.25, 3.0, 1.5)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "cohort_series.csv", index=False)
    print("patients", len(d), "series available", len(img))
    return d


def cohort():
    return pd.read_csv(OUT / "cohort_series.csv")


# ---------------------------------------------------------------- s0
def s0():
    d = cohort()
    txt = d[["series_description", "scan_options", "sequence_name", "sequence_variant"]].fillna("").astype(str).agg(" ".join, axis=1).str.upper()
    d["S0"] = txt.apply(lambda t: any(k in t for k in KEYWORDS)).astype(int)
    d[["case", "series_name", "S0"]].to_csv(OUT / "screen_s0.csv", index=False)
    print("S0 flagged", int(d.S0.sum()))


# ---------------------------------------------------------------- geometry helpers
def load_canon(path):
    """Return array in RAS orientation (x = left->right, y = posterior->anterior, z = inferior->superior) and voxel sizes."""
    im = nib.as_closest_canonical(nib.load(str(path)))
    return np.asanyarray(im.dataobj), np.array(im.header.get_zooms()[:3], dtype=float)


def seg_path(series_name):
    return EXT / "seg" / f"{series_name}_SEG.nii.gz"


def s1_one(series_name):
    lab, zoom = load_canon(seg_path(series_name))
    lab = np.rint(lab).astype(int)
    v, dsc = lab == VERT, lab == DISC
    cc, n = ndimage.label(v)
    if n == 0:
        return dict(n_vert_components=0, S1_tall=0, S1_nodisc=0, S1=0, max_height_ratio=np.nan)
    sl = ndimage.find_objects(cc)
    zr = np.array([[s[2].start, s[2].stop - 1] for s in sl])               # inclusive z index range
    height = (zr[:, 1] - zr[:, 0] + 1) * zoom[2]
    med = float(np.median(height))
    tall = bool((height > 1.6 * med).any())
    disc_z = np.flatnonzero(dsc.any(axis=(0, 1)))
    order = np.argsort(zr.mean(axis=1))
    nodisc = False
    for a, b in zip(order[:-1], order[1:]):                                  # a below b
        lo, hi = zr[a, 1], zr[b, 0]
        if hi <= lo + 1 or not ((disc_z > lo) & (disc_z < hi)).any():
            nodisc = True
            break
    return dict(n_vert_components=int(n), max_height_ratio=round(float(height.max() / med), 3),
                S1_tall=int(tall), S1_nodisc=int(nodisc), S1=int(tall or nodisc))


def s1():
    d = cohort()
    rows = []
    for sn in d.series_name:
        r = s1_one(sn); r["series_name"] = sn; rows.append(r)
    r = pd.DataFrame(rows)
    r.insert(0, "case", d.case.values)
    r.to_csv(OUT / "screen_s1.csv", index=False)
    print("S1 flagged", int(r.S1.sum()), "tall", int(r.S1_tall.sum()), "no-disc", int(r.S1_nodisc.sum()), "of", len(r))


# ---------------------------------------------------------------- s2
def img_path(series_name):
    return IMG_DIR / f"{series_name}.nii.gz"


def mid_slices(lab):
    """Three sagittal slice indices nearest the left-right centroid of the vertebral segmentation."""
    xs = np.nonzero(lab == VERT)[0]
    xc = int(round(xs.mean())) if len(xs) else lab.shape[0] // 2
    xc = int(np.clip(xc, 1, lab.shape[0] - 2))
    return [xc - 1, xc, xc + 1]


def band_mask(lab2d, zoom_y):
    """Band in a sagittal slice (y, z): per row z within the vertebral extent, from 25 mm posterior to the
    posterior vertebral body border to 15 mm anterior to the anterior border; borders from vertebra+disc,
    rows without labels take the borders of the nearest labelled row."""
    ny, nz = lab2d.shape
    vd = np.isin(lab2d, [VERT, DISC])
    zz = np.flatnonzero(vd.any(axis=0))
    band = np.zeros_like(vd)
    if len(zz) == 0:
        return band
    z0, z1 = zz.min(), zz.max()
    post = np.full(nz, np.nan); ant = np.full(nz, np.nan)
    for z in zz:
        ys = np.flatnonzero(vd[:, z]); post[z], ant[z] = ys.min(), ys.max()
    for z in range(z0, z1 + 1):
        if np.isnan(post[z]):
            j = zz[np.argmin(np.abs(zz - z))]; post[z], ant[z] = post[j], ant[j]
        a = int(max(0, np.floor(post[z] - 25 / zoom_y))); b = int(min(ny - 1, np.ceil(ant[z] + 15 / zoom_y)))
        band[a:b + 1, z] = True
    return band


def s2_one(series_name):
    lab, zl = load_canon(seg_path(series_name))
    img, zi = load_canon(img_path(series_name))
    lab = np.rint(lab).astype(int)
    img = np.asarray(img, dtype=np.float32)
    if img.shape != lab.shape:
        return dict(S2=np.nan, S2_slices=np.nan, s2_note=f"shape mismatch {img.shape} vs {lab.shape}")
    xs = mid_slices(lab)
    vb = np.concatenate([img[x][lab[x] == VERT] for x in xs])
    if vb.size == 0:
        return dict(S2=np.nan, S2_slices=np.nan, s2_note="no vertebral voxels on mid slices")
    thr = 0.15 * float(np.median(vb))
    px_mm2 = zi[1] * zi[2]
    hits = 0
    for x in xs:
        sl, lb = img[x], lab[x]
        band = band_mask(lb, zi[1])
        low = sl < thr
        cc, n = ndimage.label(low, structure=np.ones((3, 3)))
        if n == 0:
            continue
        border = set(np.unique(np.concatenate([cc[0], cc[-1], cc[:, 0], cc[:, -1]]))) - {0}
        area = ndimage.sum(band, cc, index=np.arange(1, n + 1)) * px_mm2      # area of each component inside the band
        ok = [i + 1 for i in range(n) if (i + 1) not in border and area[i] >= 40]
        hits += int(len(ok) > 0)
    return dict(S2=int(hits >= 2), S2_slices=hits, s2_note="")


def s2():
    d = cohort()
    rows = []
    for i, sn in enumerate(d.series_name):
        if not img_path(sn).exists():
            r = dict(S2=np.nan, S2_slices=np.nan, s2_note="image missing")
        else:
            try:
                r = s2_one(sn)
            except Exception as e:                                           # recorded, not hidden
                r = dict(S2=np.nan, S2_slices=np.nan, s2_note=f"error: {e}")
        r["series_name"] = sn; rows.append(r)
        if i % 200 == 0:
            print("s2", i, flush=True)
    r = pd.DataFrame(rows)
    r.insert(0, "case", d.case.values)
    r.to_csv(OUT / "screen_s2.csv", index=False)
    print("S2 flagged", int(np.nansum(r.S2)), "not computable", int(r.S2.isna().sum()))


# ---------------------------------------------------------------- sample
def sample():
    d = cohort()
    for k in ("s0", "s1", "s2"):
        d = d.merge(pd.read_csv(OUT / f"screen_{k}.csv").drop(columns=["case"]), on="series_name", how="left")
    d["flag"] = ((d.S0 == 1) | (d.S1 == 1) | (d.S2 == 1)).astype(int)
    d.to_csv(OUT / "screen_all.csv", index=False)
    rng = np.random.default_rng(SEED_REVIEW)
    unfl = d[d.flag == 0].case.to_numpy()
    pick = unfl if len(unfl) <= N_UNFLAGGED else rng.choice(unfl, N_UNFLAGGED, replace=False)
    r = d[(d.flag == 1) | d.case.isin(pick)][["case", "series_name", "flag"]].copy()
    r["source"] = np.where(r.flag == 1, "flagged", "random_unflagged")
    r = r.iloc[rng.permutation(len(r))].reset_index(drop=True)
    r["code_A"] = [f"A{i + 1:04d}" for i in range(len(r))]
    # agreement subset for reader B: 20% stratified by flag status, in an independent random order
    sub = []
    for f, g in r.groupby("flag"):
        k = int(round(AGREE_FRAC * len(g)))
        sub.extend(rng.choice(g.code_A.to_numpy(), k, replace=False))
    rb = r[r.code_A.isin(sub)].copy()
    rb = rb.iloc[rng.permutation(len(rb))].reset_index(drop=True)
    rb["code_B"] = [f"B{i + 1:04d}" for i in range(len(rb))]
    r = r.merge(rb[["code_A", "code_B"]], on="code_A", how="left")
    r.to_csv(OUT / "review_key.csv", index=False)
    print("review set", len(r), "flagged", int(r.flag.sum()), "random unflagged", int((r.flag == 0).sum()),
          "agreement subset", len(rb))


# ---------------------------------------------------------------- montage rendering
def render(slices_ras, zoom, title):
    """slices_ras: list of 2-D (y, z) arrays in RAS. Display: superior up, anterior left, isotropic DISPLAY_MM,
    window 1st-99th percentile over the three slices, ruler in mm from the top edge."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ims = []
    for s in slices_ras:
        s = ndimage.zoom(s.astype(np.float32), (zoom[1] / DISPLAY_MM, zoom[2] / DISPLAY_MM), order=1)
        ims.append(s.T[::-1, ::-1])                       # rows: superior -> inferior, cols: anterior -> posterior
    allv = np.concatenate([i.ravel() for i in ims])
    lo, hi = np.percentile(allv, [1, 99])
    h, w = ims[0].shape
    fig, axs = plt.subplots(1, 3, figsize=(3 * w / 100 + 1.2, h / 100 + 0.6), dpi=100)
    for ax, im in zip(axs, ims):
        ax.imshow(im, cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear", aspect="equal")
        ax.set_xticks([])
        ticks = np.arange(0, h * DISPLAY_MM, 10)
        ax.set_yticks(ticks / DISPLAY_MM, [f"{t:.0f}" if t % 50 == 0 else "" for t in ticks], fontsize=7)
        ax.tick_params(axis="y", length=3)
        ax.grid(axis="y", color="yellow", alpha=0.18, lw=0.4)
    axs[0].set_ylabel("mm from top", fontsize=7)
    fig.suptitle(title, fontsize=9, x=0.02, ha="left")
    fig.tight_layout(pad=0.3)
    return fig


def montage_one(series_name, code, outdir):
    lab, _ = load_canon(seg_path(series_name))
    img, zoom = load_canon(img_path(series_name))
    lab = np.rint(lab).astype(int)
    xs = mid_slices(lab)
    fig = render([np.asarray(img[x], dtype=np.float32) for x in xs], zoom, code)
    fig.savefig(outdir / f"{code}.png")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return zoom[2], img.shape[2]


def montage():
    r = pd.read_csv(OUT / "review_key.csv")
    for pk in ("A", "B"):
        (REV / f"review_{pk}" / "img").mkdir(parents=True, exist_ok=True)
    geo = []
    for i, row in r.iterrows():
        zmm, nz = montage_one(row.series_name, row.code_A, REV / "review_A" / "img")
        if isinstance(row.code_B, str):
            montage_one(row.series_name, row.code_B, REV / "review_B" / "img")
        geo.append((zmm, nz))
        if i % 100 == 0:
            print("montage", i, flush=True)
    r["z_mm"] = [g[0] for g in geo]; r["n_z"] = [g[1] for g in geo]
    r.to_csv(OUT / "review_key.csv", index=False)
    package()


def reading_time(n):
    lo, hi = n * 5 / 60, n * 8 / 60                    # about 5-8 s per page, in minutes
    if hi >= 90:
        return f"{lo / 60:.1f}-{hi / 60:.1f} hours", f"{lo / 60:.1f}–{hi / 60:.1f} 小时"
    return f"{lo:.0f}-{hi:.0f} minutes", f"{lo:.0f}–{hi:.0f} 分钟"


def write_package(pk, codes):
    import shutil
    d = REV / f"review_{pk}"
    (d / "guide").mkdir(parents=True, exist_ok=True)
    for e in ("E1", "E2", "E3", "E4"):
        shutil.copy2(REV / "_examples" / f"{e}.png", d / "guide" / f"{e}.png")
    t_en, t_zh = reading_time(len(codes))
    src = ROOT / "src"
    (d / "index.html").write_text((src / "cspine_review_form.html").read_text()
                                  .replace("__CODES__", json.dumps(list(codes))).replace("__PKG__", pk), encoding="utf-8")
    (d / "guide.html").write_text((src / "cspine_review_guide.html").read_text(), encoding="utf-8")
    (d / "cover.html").write_text((src / "cspine_review_cover.html").read_text().replace("__PKG__", pk)
                                  .replace("__N__", str(len(codes))).replace("__TIME_ZH__", t_zh)
                                  .replace("__TIME__", t_en), encoding="utf-8")


START_HERE = ("1. Unzip the folder first; do not open files from inside the zip. / 请先解压，不要在压缩包内直接打开。\r\n"
              "2. Double-click index.html in the unzipped folder. / 双击解压后文件夹中的 index.html。\r\n"
              "3. Use Microsoft Edge or Google Chrome. / 请使用 Edge 或 Chrome 浏览器。\r\n")


def zip_package(pk):
    import zipfile
    d = REV / f"review_{pk}"
    files = sorted(f for f in d.rglob("*") if f.is_file())
    for f in files:                                              # Windows-safe names: ASCII, short paths
        rel = f.relative_to(REV).as_posix()
        assert rel.isascii() and len(rel) < 80, rel
    with zipfile.ZipFile(REV / f"review_{pk}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(REV).as_posix())


def package():
    r = pd.read_csv(OUT / "review_key.csv")
    write_package("A", r.code_A.tolist())
    write_package("B", r.dropna(subset=["code_B"]).sort_values("code_B").code_B.tolist())
    for pk in ("A", "B"):
        (REV / f"review_{pk}" / "START_HERE.txt").write_text(START_HERE, encoding="utf-8-sig", newline="")
        zip_package(pk)
    (REV / "START_HERE.txt").write_text(START_HERE, encoding="utf-8-sig", newline="")


# ---------------------------------------------------------------- guide examples (main dataset, outside the review set)
def examples():
    sys.path.insert(0, str(ROOT / "src"))
    import mri_dl_data as md
    s = md.subjects()
    # chosen by eye for clearly visible postoperative change (E1, E2) and two hardware-negative references
    picks = {"E1": "SCI_44", "E2": "CSM_39", "E3": "CSM_98", "E4": "Control_53"}
    (REV / "_examples").mkdir(parents=True, exist_ok=True)
    s = s.set_index("subject")
    used = {}
    for code, sid in picks.items():
        grp, hw = s.loc[sid, "group"], int(s.loc[sid, "hardware"])
        folder = md.folder_of(sid, grp)
        im = nib.as_closest_canonical(nib.load(str(folder / "MAVT2N4.nii")))
        a = np.asanyarray(im.dataobj).astype(np.float32); zoom = np.array(im.header.get_zooms()[:3], float)
        seg = np.asanyarray(nib.as_closest_canonical(nib.load(str(folder / "KMK_seg_T2space.nii"))).dataobj) > 0
        xc = int(round(np.nonzero(seg)[0].mean()))
        step = max(1, int(round(4.0 / zoom[0])))          # about 4 mm apart, like the CSpineSeg slices
        fig = render([a[xc - step], a[xc], a[xc + step]], zoom, code)
        fig.savefig(REV / "_examples" / f"{code}.png")
        import matplotlib.pyplot as plt
        plt.close(fig)
        used[code] = {"subject": sid, "group": grp, "hardware": hw}
    (REV / "_examples" / "examples_source.json").write_text(json.dumps(used, indent=1))
    print(used)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    steps = {"select": select, "s0": s0, "s1": s1, "s2": s2, "sample": sample, "montage": montage, "examples": examples, "package": package}
    if step == "all":
        for k in ["select", "s0", "s1", "s2", "sample", "examples", "montage"]:
            steps[k]()
    else:
        steps[step]()
