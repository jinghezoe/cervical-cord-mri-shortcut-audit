"""Amendment 9: group-averaged Grad-CAM maps for display (results/mri_dl_prereg_amendment9.json).

Refits, for display, the four cross-validation models of repeat index 0 for the original image condition with the
folds and seeds of the main protocol, computes Grad-CAM for every held-out subject and averages the maps by group.
Outputs: results/mri_dl/gradcam_group_maps.npz and results/mri_dl/gradcam_group_fidelity.json.
No decision rule; numbers in the manuscript continue to come from the main cross-validation run.
"""
from pathlib import Path
import json, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
import mri_dl_train as T
from mri_dl_data import build

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "mri_dl"
MID = 3  # index of the midline slice in OFFSETS_MM


def cams_for(model, x_te):
    """Grad-CAM maps (slices x H x W) per held-out subject, normalised to sum 1 over the seven slices."""
    feats, grads = {}, {}
    h1 = model.layer4.register_forward_hook(lambda m, i, o: feats.__setitem__("a", o))
    h2 = model.layer4.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    out = []
    for k in range(len(x_te)):
        xb = T.to_input(x_te[k]).to(T.DEV).requires_grad_(True)
        model.zero_grad()
        model(xb).squeeze(1).sum().backward()
        a, g = feats["a"].detach(), grads["g"].detach()
        cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x_te.shape[2:], mode="bilinear", align_corners=False).squeeze(1).cpu().numpy()
        out.append(cam / (cam.sum() + 1e-12))
    h1.remove(); h2.remove()
    return out


def main():
    img, cord, bands, meta = build()
    oof = pd.read_csv(OUT / "oof_predictions.csv")
    ref_cam = pd.read_csv(OUT / "gradcam.csv")
    maps, fid = {}, {}
    t0 = time.time()
    for task, (pos, neg) in T.TASKS.items():
        idx = np.flatnonzero(meta.group.isin([pos, neg]).to_numpy())
        y = (meta.group.to_numpy()[idx] == pos).astype(int)
        x = T.condition_inputs("original", img, cord, bands, meta, idx)
        per = {}
        for f, (tr, te) in enumerate(T.folds(meta, idx, y, 0)):
            model = T.train(x[tr], y[tr], T.SEED + f)
            lg = T.subject_logit(model, x[te])
            cams = cams_for(model, x[te])
            for j, l, c in zip(te, lg, cams):
                i = idx[j]
                rows = np.zeros(c.shape[1], bool)
                for L in meta.hardware_levels[i]:
                    if bands[i, L, 0] >= 0:
                        rows[bands[i, L, 0]:bands[i, L, 1] + 1] = True
                per[meta.subject[i]] = {"group": meta.group[i], "hardware": int(meta.hardware[i]), "logit": float(l),
                                        "cam": c, "img_mid": img[i][MID], "rows_hw": rows,
                                        "cam_hw_rows": float(c[:, rows, :].sum())}
            del model
            if T.DEV.type == "mps":
                torch.mps.empty_cache()
            print(task, "fold", f, round(time.time() - t0, 1), "s", flush=True)
        for gname in (pos, neg):
            s = [v for v in per.values() if v["group"] == gname]
            maps[f"{task}__{gname}__cam_mid"] = np.mean([v["cam"][MID] for v in s], axis=0)
            maps[f"{task}__{gname}__cam_all"] = np.mean([v["cam"].mean(0) for v in s], axis=0)
            maps[f"{task}__{gname}__img_mid"] = np.mean([v["img_mid"] for v in s], axis=0)
            maps[f"{task}__{gname}__n"] = np.array(len(s))
        for hw in (1, 0):
            s = [v for v in per.values() if v["hardware"] == hw]
            maps[f"{task}__hw{hw}__row_profile"] = np.mean([v["cam"].sum(axis=(0, 2)) for v in s], axis=0)
            maps[f"{task}__hw{hw}__n"] = np.array(len(s))
        hwp = [v for v in per.values() if v["hardware"] == 1]
        maps[f"{task}__hw_row_share"] = np.mean([v["rows_hw"] for v in hwp], axis=0)
        r0 = oof[(oof.task == task) & (oof.condition == "original") & (oof.repeat == 0)].set_index("subject").logit
        subj = [s for s in per if s in r0.index]
        rc = ref_cam[ref_cam.task == task].set_index("subject")
        hs = [s for s in per if s in rc.index and per[s]["hardware"] == 1]
        fid[task] = {
            "n_subjects": len(per),
            "spearman_logit_vs_main_run_repeat0": round(float(spearmanr([per[s]["logit"] for s in subj],
                                                                          r0.loc[subj]).correlation), 3),
            "n_hardware_positive": len(hs),
            "spearman_cam_hw_share_vs_main_run": round(float(spearmanr([per[s]["cam_hw_rows"] for s in hs],
                                                                         rc.loc[hs].cam_hw_rows).correlation), 3),
            "mean_cam_hw_share_refit": round(float(np.mean([per[s]["cam_hw_rows"] for s in hs])), 3),
            "mean_cam_hw_share_main_run": round(float(rc.loc[hs].cam_hw_rows.mean()), 3),
        }
    np.savez_compressed(OUT / "gradcam_group_maps.npz", **maps)
    fid["protocol"] = "results/mri_dl_prereg_amendment9.json"
    fid["device"] = str(T.DEV)
    fid["torch"] = torch.__version__
    fid["minutes"] = round((time.time() - t0) / 60, 1)
    (OUT / "gradcam_group_fidelity.json").write_text(json.dumps(fid, indent=1))
    print(json.dumps(fid, indent=1))


if __name__ == "__main__":
    main()
