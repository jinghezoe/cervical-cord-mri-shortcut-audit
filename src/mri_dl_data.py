"""Image inputs for the convolutional network analysis of spinal hardware (protocol: results/mri_dl_prereg.json).

For every subject with a cord mask and valid vertebral labels (50 controls, 37 CSM, 12 SCI) we take
seven sagittal T2 slices at fixed left-right offsets from the cord centre (-18 to +18 mm, 6 mm apart),
so that both the cord (midline) and the paravertebral region where lateral-mass screws and rods lie
(about +-14 mm) are covered. Each slice is cropped to 192 (cranio-caudal) x 128 (antero-posterior)
voxels around the cord, scaled to [0, 1] by the 1st-99.5th percentile of the subject's crop, and stored
together with the dilated cord mask and the cranio-caudal extent of every vertebral level.

Output: results/mri_dl/cache/inputs.npz (regenerable; raw data are only read).
"""
from pathlib import Path
import json
import numpy as np
import nibabel as nib
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "mri_mendeley"
RES = ROOT / "results"
CACHE = RES / "mri_dl" / "cache" / "inputs.npz"
FOLDER = {"Control": "Controls", "CSM": "CSM", "SCI": "SCI"}
TAG = {"Control": "C", "CSM": "MY", "SCI": "SCI"}

OFFSETS_MM = (-18, -12, -6, 0, 6, 12, 18)
VOX_X = 1.2                       # left-right voxel size (mm)
H, W = 192, 128                   # crop: cranio-caudal x antero-posterior voxels
Y_POST, Y_ANT = 56, 72            # voxels posterior / anterior of the cord centre
CORD_DILATE = 2                   # voxels; dilation of the cord mask for the cord-only / cord-removed inputs
MAX_LEVEL = 19                    # C1..T12; larger labels mark an unusable label file


def subjects():
    """Subjects analysed: those in the hardware table with a usable vertebral label file."""
    hw = pd.read_csv(RES / "mri_hardware_levels.csv")
    lv = pd.read_csv(RES / "mri_level_features.csv")
    bad = set(lv[lv.level > MAX_LEVEL].subject)
    s = hw.groupby(["subject", "group"]).agg(hardware=("subject_has_hardware", "max")).reset_index()
    s = s[~s.subject.isin(bad)].sort_values(["group", "subject"]).reset_index(drop=True)
    levels = hw[hw.hardware_flag == 1].groupby("subject")["level"].apply(lambda x: sorted(int(v) for v in x)).to_dict()
    s["hardware_levels"] = [levels.get(sid, []) for sid in s.subject]
    return s


def folder_of(sid, group):
    num = sid.split("_")[1]
    return DATA / FOLDER[group] / f"{num}_{TAG[group]}_ProcData"


def crop2d(vol, x, y0, z0):
    """Sagittal slice x, rows = z (superior at top), cols = y (posterior left -> anterior right), zero padded."""
    out = np.zeros((H, W), dtype=np.float32)
    sl = vol[x]                                    # (y, z)
    ny, nz = sl.shape
    ys, zs = np.arange(y0, y0 + W), np.arange(z0, z0 + H)
    vy, vz = (ys >= 0) & (ys < ny), (zs >= 0) & (zs < nz)
    block = sl[np.ix_(ys[vy], zs[vz])].T           # (z, y)
    out[np.ix_(np.flatnonzero(vz), np.flatnonzero(vy))] = block
    return out[::-1]                               # superior at row 0


def prepare(folder):
    t2 = np.asarray(nib.load(folder / "MAVT2N4.nii").dataobj).astype(np.float32)
    seg = np.asarray(nib.load(folder / "KMK_seg_T2space.nii").dataobj) > 0
    lab = np.rint(np.asarray(nib.load(folder / "KMK_seg_T2space_labeled.nii").dataobj)).astype(int)
    xs, ys, zs = np.nonzero(seg)
    xc, yc = int(round(xs.mean())), int(round(ys.mean()))
    zc = int(round((zs.min() + zs.max()) / 2))
    y0, z0 = yc - Y_POST, zc - H // 2
    segd = ndimage.binary_dilation(seg, iterations=CORD_DILATE)
    xi = [int(np.clip(xc + round(o / VOX_X), 0, t2.shape[0] - 1)) for o in OFFSETS_MM]
    img = np.stack([crop2d(t2, x, y0, z0) for x in xi])
    cord = np.stack([crop2d(segd.astype(np.float32), x, y0, z0) for x in xi]) > 0.5
    lo, hi = np.percentile(img[img > 0], [1, 99.5]) if (img > 0).any() else (0, 1)
    img = np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)
    # cranio-caudal extent of each vertebral level, in crop rows (row 0 = most superior)
    bands = np.full((MAX_LEVEL + 1, 2), -1, dtype=np.int16)
    for L in sorted(set(np.unique(lab[seg])) - {0}):
        if L > MAX_LEVEL:
            continue
        zz = np.flatnonzero((seg & (lab == L)).any(axis=(0, 1)))
        r0, r1 = H - 1 - (zz.max() - z0), H - 1 - (zz.min() - z0)
        r0, r1 = max(int(r0), 0), min(int(r1), H - 1)
        if r1 >= r0:
            bands[L] = (r0, r1)
    return img.astype(np.float16), cord, bands


def build(force=False):
    if CACHE.exists() and not force:
        return load()
    s = subjects()
    imgs, cords, bands = [], [], []
    for sid, grp in zip(s.subject, s.group):
        i, c, b = prepare(folder_of(sid, grp))
        imgs.append(i); cords.append(c); bands.append(b)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, img=np.stack(imgs), cord=np.stack(cords), bands=np.stack(bands),
                        subject=s.subject.to_numpy().astype(str), group=s.group.to_numpy().astype(str),
                        hardware=s.hardware.to_numpy().astype(int),
                        hardware_levels=np.array([json.dumps(v) for v in s.hardware_levels]).astype(str))
    return load()


def load():
    d = np.load(CACHE, allow_pickle=False)
    meta = pd.DataFrame({"subject": d["subject"], "group": d["group"], "hardware": d["hardware"],
                         "hardware_levels": [json.loads(v) for v in d["hardware_levels"]]})
    return d["img"].astype(np.float32), d["cord"], d["bands"], meta


if __name__ == "__main__":
    img, cord, bands, meta = build(force=True)
    print(img.shape, cord.shape, bands.shape)
    print(meta.groupby("group").agg(n=("subject", "size"), hardware=("hardware", "sum")))
