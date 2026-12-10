"""Cross-validated convolutional network on sagittal T2 crops (protocol: results/mri_dl_prereg.json).

For each task (SCI vs control, SCI vs CSM) and input condition (original, hardware_masked, cord_removed,
cord_only), an ImageNet-initialised ResNet-18 is fine-tuned in 5 repeats x 4-fold stratified group
cross-validation. Out-of-fold subject scores are written to results/mri_dl/oof_predictions.csv.
For the original condition the held-out subjects are also scored with each vertebral level occluded
(results/mri_dl/occlusion.csv) and, in repeat 1, with Grad-CAM (results/mri_dl/gradcam.csv).

Usage: python src/mri_dl_train.py [--repeats 5] [--tasks sci_control sci_csm] [--conditions ...]
Finished (task, condition, repeat, fold) cells are cached in results/mri_dl/cells/ and skipped on rerun.
"""
from pathlib import Path
import argparse, json, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from torchvision.models import resnet18, ResNet18_Weights

sys.path.insert(0, str(Path(__file__).parent))
from mri_dl_data import build, MAX_LEVEL

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "mri_dl"
CELLS = OUT / "cells"
SEED = 20261112
TASKS = {"sci_control": ("SCI", "Control"), "sci_csm": ("SCI", "CSM")}
CONDITIONS = ["original", "hardware_masked", "cord_removed", "cord_only"]
# Amendment 1 (results/mri_dl_prereg_amendment1.json, exploratory): constant fill value 0
CONST_CONDITIONS = ["hardware_masked_const", "cord_removed_const", "cord_only_const"]
# Amendment 2 (results/mri_dl_prereg_amendment2.json, exploratory)
AMEND2_CONDITIONS = ["mask_only", "cord_only_hwmasked_const"]
SCT_CONDITIONS = ["mask_only_sct", "cord_only_const_sct", "cord_only_hwmasked_const_sct"]  # amendment 3: cord mask from uniform re-segmentation
EPOCHS, BATCH, LR, WD = 15, 32, 1e-4, 1e-4
DUP = ("SCI_90", "CSM_91")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ---------------------------------------------------------------- inputs per condition
def mask_rows(img_s, bands_s, levels, const=None):
    """Set the rows of the given levels +-1 to each slice's mean, or to `const` (img_s: slices x H x W)."""
    out = img_s.copy()
    lv = set()
    for L in levels:
        lv |= {L - 1, L, L + 1}
    rows = np.zeros(img_s.shape[1], bool)
    for L in lv:
        if 1 <= L <= MAX_LEVEL and bands_s[L, 0] >= 0:
            rows[bands_s[L, 0]:bands_s[L, 1] + 1] = True
    fill = img_s.mean(axis=(1, 2), keepdims=True) if const is None else np.full((img_s.shape[0], 1, 1), const, img_s.dtype)
    out[:, rows, :] = np.broadcast_to(fill, out[:, rows, :].shape)
    return out, rows


def pseudo_levels(meta, idx):
    """Hardware level sets for masking: real sets, or for hardware-negative subjects a set drawn from
    the hardware-positive subjects of the same task (seed SEED)."""
    rng = np.random.default_rng(SEED)
    pool = [meta.hardware_levels[i] for i in idx if meta.hardware[i] == 1]
    return {i: (meta.hardware_levels[i] if meta.hardware[i] == 1 else pool[rng.integers(len(pool))]) for i in idx}


def condition_inputs(cond, img, cord, bands, meta, idx):
    x = img[idx].copy()
    if cond == "mask_only":
        return cord[idx].astype(np.float32)
    if cond == "cord_only_hwmasked_const":
        x = np.where(cord[idx], x, np.float32(0.0))
        lv = pseudo_levels(meta, idx)
        for k, i in enumerate(idx):
            x[k], _ = mask_rows(x[k], bands[i], lv[i], 0.0)
        return x
    const = None
    if cond.endswith("_const"):
        cond, const = cond[:-6], 0.0
    if cond == "original":
        return x
    if cond == "hardware_masked":
        lv = pseudo_levels(meta, idx)
        for k, i in enumerate(idx):
            x[k], _ = mask_rows(x[k], bands[i], lv[i], const)
        return x
    fill = x.mean(axis=(2, 3), keepdims=True) if const is None else np.float32(const)
    m = cord[idx]
    if cond == "cord_removed":
        return np.where(m, fill, x)
    if cond == "cord_only":
        return np.where(m, x, fill)
    raise ValueError(cond)


# ---------------------------------------------------------------- model
def make_model():
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m


def to_input(x):
    """x: (N, H, W) in [0, 1] -> normalised 3-channel tensor."""
    t = torch.as_tensor(x, dtype=torch.float32).unsqueeze(1).repeat(1, 3, 1, 1)
    return (t - MEAN) / STD


def augment(x, gen):
    """Random affine (translation +-8 px, rotation +-5 deg, scale 0.9-1.1) and gamma 0.8-1.25 on (N, H, W)."""
    n, h, w = x.shape
    ang = (torch.rand(n, generator=gen) * 10 - 5) * np.pi / 180
    sc = torch.rand(n, generator=gen) * 0.2 + 0.9
    tx = (torch.rand(n, generator=gen) * 16 - 8) * 2 / w
    ty = (torch.rand(n, generator=gen) * 16 - 8) * 2 / h
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin * h / w, tx], 1), torch.stack([sin * w / h, cos, ty], 1)], 1)
    t = torch.as_tensor(x, dtype=torch.float32).unsqueeze(1)
    grid = F.affine_grid(theta, t.shape, align_corners=False)
    t = F.grid_sample(t, grid, align_corners=False, padding_mode="zeros").squeeze(1)
    gamma = torch.exp((torch.rand(n, 1, 1, generator=gen) * 2 - 1) * np.log(1.25))
    return t.clamp(0, 1) ** gamma


def train(xtr, ytr, seed):
    """xtr: (subjects, slices, H, W); ytr: (subjects,). Returns the fitted model."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    ns = xtr.shape[1]
    X = xtr.reshape(-1, *xtr.shape[2:])
    Y = np.repeat(ytr, ns).astype(np.float32)
    model = make_model().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    steps = EPOCHS * int(np.ceil(len(X) / BATCH))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    pw = torch.tensor([float((Y == 0).sum() / max((Y == 1).sum(), 1))], dtype=torch.float32, device=DEV)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    model.train()
    for ep in range(EPOCHS):
        perm = torch.randperm(len(X), generator=gen).numpy()
        for b in range(0, len(X), BATCH):
            j = perm[b:b + BATCH]
            xb = to_input(augment(X[j], gen).numpy()).to(DEV)
            yb = torch.as_tensor(Y[j]).to(DEV)
            opt.zero_grad()
            loss = lossf(model(xb).squeeze(1), yb)
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    return model


@torch.no_grad()
def subject_logit(model, xs):
    """xs: (subjects, slices, H, W) -> mean slice logit per subject."""
    n, ns = xs.shape[:2]
    out = []
    for b in range(0, n * ns, 64):
        out.append(model(to_input(xs.reshape(-1, *xs.shape[2:])[b:b + 64]).to(DEV)).squeeze(1).float().cpu())
    return torch.cat(out).view(n, ns).mean(1).numpy()


def occlusion(model, x_te, idx_te, bands, meta):
    """Drop in subject logit when each vertebral level is set to the slice mean."""
    base = subject_logit(model, x_te)
    rows = []
    for k, i in enumerate(idx_te):
        levels = [L for L in range(1, MAX_LEVEL + 1) if bands[i, L, 0] >= 0]
        batch = []
        for L in levels:
            xo = x_te[k].copy()
            r0, r1 = bands[i, L]
            xo[:, r0:r1 + 1, :] = xo.mean(axis=(1, 2), keepdims=True)
            batch.append(xo)
        lo = subject_logit(model, np.stack(batch))
        hw = set(meta.hardware_levels[i])
        rows += [{"subject": meta.subject[i], "level": L, "hardware_level": int(L in hw), "base_logit": float(base[k]),
                  "drop": float(base[k] - lo[j]), "band_rows": int(bands[i, L, 1] - bands[i, L, 0] + 1)}
                 for j, L in enumerate(levels)]
    return rows


def gradcam(model, x_te, idx_te, bands, cord, meta):
    """Grad-CAM on layer4 for each held-out subject; summed over its slices."""
    feats, grads = {}, {}
    h1 = model.layer4.register_forward_hook(lambda m, i, o: feats.__setitem__("a", o))
    h2 = model.layer4.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    rows = []
    for k, i in enumerate(idx_te):
        xb = to_input(x_te[k]).to(DEV).requires_grad_(True)
        model.zero_grad()
        model(xb).squeeze(1).sum().backward()
        a, g = feats["a"].detach(), grads["g"].detach()
        cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x_te.shape[2:], mode="bilinear", align_corners=False).squeeze(1).cpu().numpy()
        total = cam.sum() + 1e-12
        hw = meta.hardware_levels[i]
        rows_exact = np.zeros(x_te.shape[2], bool)
        for L in hw:
            if bands[i, L, 0] >= 0:
                rows_exact[bands[i, L, 0]:bands[i, L, 1] + 1] = True
        cm = cord[i]
        rows.append({"subject": meta.subject[i], "hardware": int(meta.hardware[i]),
                     "cam_hw_rows": float(cam[:, rows_exact, :].sum() / total), "area_hw_rows": float(rows_exact.mean()),
                     "cam_cord": float(cam[cm].sum() / total), "area_cord": float(cm.mean())})
    h1.remove(); h2.remove()
    return rows


# ---------------------------------------------------------------- cross-validation
def folds(meta, idx, y, repeat):
    groups = np.array([DUP[0] if meta.subject[i] == DUP[1] else meta.subject[i] for i in idx])
    cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED + repeat)
    return list(cv.split(np.zeros(len(idx)), y, groups))


def run(tasks, conditions, repeats):
    img, cord, bands, meta = build()
    CELLS.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        pos, neg = TASKS[task]
        idx = np.flatnonzero(meta.group.isin([pos, neg]).to_numpy())
        y = (meta.group.to_numpy()[idx] == pos).astype(int)
        for cond in conditions:
            if cond.endswith("_sct"):
                from mri_dl_reseg import load_cord_sct
                x = condition_inputs(cond[:-4], img, load_cord_sct(meta), bands, meta, idx)
            else:
                x = condition_inputs(cond, img, cord, bands, meta, idx)
            for r in range(repeats):
                for f, (tr, te) in enumerate(folds(meta, idx, y, r)):
                    cell = CELLS / f"{task}__{cond}__r{r}_f{f}.json"
                    if cell.exists():
                        continue
                    t0 = time.time()
                    model = train(x[tr], y[tr], SEED + 100 * r + f)
                    lg = subject_logit(model, x[te])
                    res = {"task": task, "condition": cond, "repeat": r, "fold": f, "device": str(DEV),
                           "torch": torch.__version__,
                           "pred": [{"subject": meta.subject[idx[j]], "group": meta.group[idx[j]], "y": int(y[j]),
                                     "logit": float(l)} for j, l in zip(te, lg)]}
                    if cond == "original":
                        res["occlusion"] = occlusion(model, x[te], idx[te], bands, meta)
                        if r == 0:
                            res["gradcam"] = gradcam(model, x[te], idx[te], bands, cord, meta)
                    res["seconds"] = round(time.time() - t0, 1)
                    cell.write_text(json.dumps(res))
                    print(f"{task} {cond} r{r} f{f}: {res['seconds']} s", flush=True)
                    del model
                    if DEV.type == "mps":
                        torch.mps.empty_cache()
    collect()


def collect():
    pred, occ, cam = [], [], []
    for p in sorted(CELLS.glob("*.json")):
        d = json.loads(p.read_text())
        key = {"task": d["task"], "condition": d["condition"], "repeat": d["repeat"], "fold": d["fold"]}
        pred += [{**key, **r} for r in d["pred"]]
        occ += [{**key, **r} for r in d.get("occlusion", [])]
        cam += [{**key, **r} for r in d.get("gradcam", [])]
    pd.DataFrame(pred).to_csv(OUT / "oof_predictions.csv", index=False)
    pd.DataFrame(occ).to_csv(OUT / "occlusion.csv", index=False)
    pd.DataFrame(cam).to_csv(OUT / "gradcam.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS, help="also: " + " ".join(CONST_CONDITIONS + AMEND2_CONDITIONS + SCT_CONDITIONS))
    a = ap.parse_args()
    run(a.tasks, a.conditions, a.repeats)
