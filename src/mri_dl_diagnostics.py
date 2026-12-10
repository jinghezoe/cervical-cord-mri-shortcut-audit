"""Post hoc diagnostics (not pre-specified): simple image statistics that could carry group information
without reflecting cord damage. Each statistic is scored by AUROC (positive class = SCI; values below 0.5
mean SCI has lower values; in "CSM with vs without hardware" the positive class is hardware). Output: results/mri_dl/post_hoc_diagnostics.json
"""
from pathlib import Path
import json, sys
import numpy as np
import nibabel as nib
from scipy import ndimage
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from mri_dl_data import load, folder_of

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "mri_dl" / "post_hoc_diagnostics.json"


def stats():
    img, cord, bands, meta = load()
    n = len(img)
    fill = img.mean(axis=(2, 3))
    f = {
        "slice_mean_fill_value": fill.mean(1),
        "crop_zero_fraction": (img == 0).reshape(n, -1).mean(1),
        "dilated_cord_area_fraction": cord.reshape(n, -1).mean(1),
        "cord_mean_intensity": np.array([img[i][cord[i]].mean() for i in range(n)]),
    }
    raw_zero, corner_zero, rough, wobble, ncomp = [], [], [], [], []
    for s, g in zip(meta.subject, meta.group):
        seg = np.asarray(nib.load(folder_of(s, g) / "KMK_seg_T2space.nii").dataobj) > 0
        zs = np.flatnonzero(seg.any((0, 1)))
        area = seg.sum((0, 1))[zs]
        xc = np.array([np.nonzero(seg[:, :, z])[0].mean() for z in zs])
        rough.append(float(np.median(np.abs(np.diff(area))) / np.median(area)))
        wobble.append(float(np.median(np.abs(np.diff(xc)))))
        ncomp.append(ndimage.label(seg)[1])
        v = np.asarray(nib.load(folder_of(s, g) / "MAVT2N4.nii").dataobj)
        raw_zero.append(float((v == 0).mean()))
        c = np.concatenate([v[:, :20, :20].ravel(), v[:, -20:, -20:].ravel(), v[:, :20, -20:].ravel(), v[:, -20:, :20].ravel()])
        corner_zero.append(float((c == 0).mean()))
    f["raw_volume_zero_fraction"] = np.array(raw_zero)
    f["raw_corner_zero_fraction"] = np.array(corner_zero)
    f["mask_area_roughness"] = np.array(rough)        # median |slice-to-slice change in cord area| / median area
    f["mask_lr_centreline_wobble"] = np.array(wobble)  # median |slice-to-slice left-right centroid shift| (voxels)
    f["mask_components"] = np.array(ncomp, float)
    return f, meta.group.to_numpy(), meta.hardware.to_numpy()


def main():
    f, g, hw = stats()
    res = {"note": "post hoc, exploratory; AUROC with SCI as positive class", "auroc": {}, "group_median": {}}
    for a, b in [("SCI", "Control"), ("SCI", "CSM"), ("CSM", "Control")]:
        m = np.isin(g, [a, b])
        y = g[m] == a
        res["auroc"][f"{a} vs {b}"] = {k: round(float(roc_auc_score(y, v[m])), 3) for k, v in f.items()}
    m = hw == 1                                       # subjects with visible hardware only
    y = g[m] == "SCI"
    res["auroc"]["SCI vs CSM, hardware-positive only"] = {k: round(float(roc_auc_score(y, v[m])), 3) for k, v in f.items()}
    m = g == "CSM"
    res["auroc"]["CSM with vs without hardware"] = {k: round(float(roc_auc_score(hw[m] == 1, v[m])), 3) for k, v in f.items()}
    for grp in ["Control", "CSM", "SCI"]:
        res["group_median"][grp] = {k: round(float(np.median(v[g == grp])), 4) for k, v in f.items()}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
