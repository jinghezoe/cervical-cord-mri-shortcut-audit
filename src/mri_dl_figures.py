"""Figure for the convolutional network hardware analysis (style: docs/figure_spec.md).

Output: results/mri_dl/fig_mri_cnn_hardware.{pdf,png}
(a) subject-level AUROC (95% CI) by input condition for SCI vs control and SCI vs CSM, hardware flag as open marker;
(b) mean occlusion drop by vertebral level in SCI (SCI vs control models) with the share of SCI subjects whose
    hardware covers that level; (c) observed vs area-expected hardware share of occlusion importance per SCI subject;
(d) Grad-CAM share inside hardware-level rows vs their area share; (e) Grad-CAM examples (white bar = levels with
    visible hardware). The examples come from the repeat-1 fold that held out the shown subjects, refitted with
    that fold's seed for display (summary numbers come from the cross-validation run itself).
"""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import paper_style as ps
from paper_style import C, MM, DOUBLE, FS_ANN
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "mri_dl"
LEVEL = {i: f"C{i}" for i in range(1, 8)} | {i: f"T{i-7}" for i in range(8, 20)}
COND = [("original", "Original", "o"), ("hardware_masked", "Hardware levels masked", "s"),
        ("cord_removed", "Cord removed", "^"), ("cord_only", "Cord only", "D")]
TASK = [("sci_control", "SCI vs control"), ("sci_csm", "SCI vs CSM")]
EXAMPLES = ("SCI_42", None)        # SCI example; the control is the first control held out in the same fold


def panel_auroc(ax, res):
    """Filled black: pre-specified inputs. Open grey: exploratory amendments (constant fill; cord-only checks)."""
    d = res["discrimination"]
    xt, xl = [], []
    labels = ["Original", "Hardware\nlevels\nmasked", "Cord\nremoved", "Cord\nonly", "Cord only,\nhardware\nlevels masked",
              "Mask\noutline\nonly", "Hardware\nflag"]
    for g, (task, lab) in enumerate(TASK):
        base = g * 8
        am1 = (res.get("amendment1_exploratory") or {}).get("discrimination", {}).get(task, {})
        am2 = (res.get("amendment2_exploratory") or {}).get("discrimination", {}).get(task, {})
        for k, (c, _, m) in enumerate(COND):
            v = d[task][c]
            has = f"{c}_const" in am1
            x = base + k - (0.17 if has else 0)
            ps.ci(ax, x, *v["ci95"], color=C["ink"])
            ax.plot(x, v["auroc"], m, color=C["ink"], ms=ps.MS, zorder=3)
            if has:
                v2 = am1[f"{c}_const"]
                ps.ci(ax, x + 0.34, *v2["ci95"], color=C["tag"])
                ax.plot(x + 0.34, v2["auroc"], m, mfc="white", mec=C["tag"], ms=ps.MS, zorder=3)
        for k, (c, m) in enumerate([("cord_only_hwmasked_const", "D"), ("mask_only", "v")]):
            if c in am2:
                v2 = am2[c]
                ps.ci(ax, base + 4 + k, *v2["ci95"], color=C["tag"])
                ax.plot(base + 4 + k, v2["auroc"], m, mfc="white", mec=C["tag"], ms=ps.MS, zorder=3)
        v = d[task]["hardware_flag_reference"]
        ps.ci(ax, base + 6, *v["ci95"], color=C["ink2"])
        ax.plot(base + 6, v["auroc"], "_", color=C["ink2"], ms=6, mew=1.2, zorder=3)
        ax.text(base + 3, 1.06, lab, ha="center", va="bottom", fontsize=ps.FS)
        xt += [base + k for k in range(7)]
        xl += labels
    ax.plot([], [], "o", color=C["ink"], ms=ps.MS, label="Pre-specified")
    ax.plot([], [], "o", mfc="white", mec=C["tag"], ms=ps.MS, label="Exploratory (amendments)")
    ax.legend(loc="lower left", ncol=2, handletextpad=0.3, borderaxespad=0.2, columnspacing=1.0)
    ax.axvline(7, color=C["grid"], lw=0.6)
    ax.axhline(0.5, color=C["ink2"], lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.set_xticks(xt, xl, fontsize=6.5)
    ax.set_xlim(-0.6, 14.6)
    ax.set_ylim(0.2, 1.04)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Subject-level AUROC (95% CI)")
    ps.hgrid(ax)


def panel_levels(ax, axb, res, meta):
    prof = pd.read_csv(OUT / "occlusion_level_profile.csv")
    p = prof[(prof.task == "sci_control") & (prof.group == "SCI") & (prof.level <= 9)]
    sci = meta[meta.group == "SCI"]
    levels = list(range(1, 10))
    share = [np.mean([L in v for v in sci.hardware_levels]) for L in levels]
    axb.bar(levels, share, color=C["registry"], width=0.7)
    axb.set_ylim(0, 1)
    axb.set_yticks([0, 0.5, 1], ["0", "50", "100"])
    axb.set_ylabel("SCI with\nhardware (%)")
    axb.set_xticks(levels, [LEVEL[L] for L in levels])
    ax.plot(p.level, p.mean_drop, "-o", color=C["sci"], ms=3)
    ax.axhline(0, color=C["ink2"], lw=0.6)
    ax.set_ylabel("Mean logit drop\nwhen level occluded")
    ax.set_xticks(levels, [])
    ax.set_xlim(0.4, 9.6)
    axb.set_xlim(0.4, 9.6)


def panel_share(ax, res):
    o = res["occlusion"]["sci_control_SCI"]
    per = pd.DataFrame(o["per_subject"])
    ax.plot([0, 1], [0, 1], color=C["ink2"], lw=0.6, ls=(0, (3, 2)))
    ax.plot(per.expected, per.share, "o", color=C["sci"], ms=3.5)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("Area-expected share")
    ax.set_ylabel("Observed share of\nocclusion importance")
    lo, hi = o["ratio_ci95"]
    ax.text(0.04, 0.96, f"ratio {o['ratio']:.2f}\n[{lo:.2f}, {hi:.2f}]", transform=ax.transAxes, va="top",
            fontsize=FS_ANN)
    ax.set_aspect("equal")


def panel_cam(ax, res):
    """Grad-CAM share inside hardware-level rows vs the rows' area share (hardware-positive subjects, repeat 1)."""
    g = res["gradcam_repeat1"]
    items = [("SCI vs\ncontrol", g["sci_control"]["hardware_positive"]), ("SCI vs\nCSM", g["sci_csm"]["hardware_positive"])]
    x = np.arange(len(items))
    ax.bar(x - 0.18, [v["area_fraction_hardware_rows"] for _, v in items], 0.34, color=C["registry"], label="Area share")
    ax.bar(x + 0.18, [v["cam_fraction_hardware_rows"] for _, v in items], 0.34, color=C["ink2"], label="Grad-CAM share")
    for i, (_, v) in enumerate(items):
        ax.text(i + 0.18, v["cam_fraction_hardware_rows"] + 0.015, f"{v['cam_fraction_hardware_rows']:.2f}", ha="center",
                va="bottom", fontsize=FS_ANN)
        ax.text(i - 0.18, v["area_fraction_hardware_rows"] + 0.015, f"{v['area_fraction_hardware_rows']:.2f}", ha="center",
                va="bottom", fontsize=FS_ANN)
    ax.set_xticks(x, [k for k, _ in items])
    ax.set_ylim(0, 0.65)
    ax.set_ylabel("Share in hardware-level rows")
    ax.legend(loc="upper right", handlelength=1.0)


def example_cams():
    import torch
    import torch.nn.functional as F
    import mri_dl_train as T
    from mri_dl_data import load
    img, cord, bands, meta = load()
    idx = np.flatnonzero(meta.group.isin(["SCI", "Control"]).to_numpy())
    y = (meta.group.to_numpy()[idx] == "SCI").astype(int)
    for f, (tr, te) in enumerate(T.folds(meta, idx, y, 0)):
        if EXAMPLES[0] in set(meta.subject[idx[te]]):
            break
    x = img[idx]
    model = T.train(x[tr], y[tr], T.SEED + f)
    ctrl = next(meta.subject[idx[j]] for j in te if y[j] == 0)
    out = {}
    for sid in (EXAMPLES[0], ctrl):
        i = int(np.flatnonzero(meta.subject.to_numpy() == sid)[0])
        feats, grads = {}, {}
        h1 = model.layer4.register_forward_hook(lambda m, a, o: feats.__setitem__("a", o))
        h2 = model.layer4.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
        xb = T.to_input(img[i]).to(T.DEV).requires_grad_(True)
        model.zero_grad()
        logit = model(xb).squeeze(1)
        logit.sum().backward()
        h1.remove(); h2.remove()
        a, g = feats["a"].detach(), grads["g"].detach()
        cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=img.shape[2:], mode="bilinear", align_corners=False).squeeze(1).cpu().numpy()
        out[sid] = {"img": img[i], "cam": cam / (cam.max() + 1e-12), "bands": bands[i],
                    "hw": meta.hardware_levels[i], "logit": float(logit.mean().detach().cpu())}
    return out


def panel_examples(fig, gs, cams):
    cmap = LinearSegmentedColormap.from_list("cam", [(1, 0.85, 0.2, 0), (1, 0.85, 0.2, 0.55), (0.84, 0.37, 0.0, 0.85)])
    show = [(1, "-12 mm"), (3, "Midline"), (5, "+12 mm")]   # OFFSETS_MM index: 1 = -12, 3 = 0, 5 = +12
    axes = []
    for r, (sid, d) in enumerate(cams.items()):
        grp = "SCI" if sid.startswith("SCI") else "Control"
        for k, (sl, lab) in enumerate(show):
            ax = fig.add_subplot(gs[r * 3 + k])
            ax.imshow(d["img"][sl], cmap="gray", vmin=0, vmax=1, interpolation="none")
            ax.imshow(d["cam"][sl], cmap=cmap, vmin=0, vmax=1, interpolation="bilinear")
            for L in d["hw"]:
                r0, r1 = d["bands"][L]
                ax.plot([2, 2], [r0, r1], color="white", lw=2.0, solid_capstyle="butt")
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f"{grp}, {lab}", fontsize=6.5, pad=2)
            axes.append(ax)
    return axes


def main():
    from mri_dl_data import load
    res = json.loads((OUT / "mri_dl_results.json").read_text())
    _, _, _, meta = load()
    cams = example_cams()
    fig = ps.figure(DOUBLE, 170)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.05, 0.95, 1.3], width_ratios=[1.2, 1, 0.95])
    ax_a = fig.add_subplot(gs[0, :])
    sub = gs[1, 0].subgridspec(2, 1, height_ratios=[1.6, 1], hspace=0.08)
    ax_b, ax_b2 = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    ax_c = fig.add_subplot(gs[1, 1])
    ax_e = fig.add_subplot(gs[1, 2])
    panel_auroc(ax_a, res)
    panel_levels(ax_b, ax_b2, res, meta)
    panel_share(ax_c, res)
    panel_cam(ax_e, res)
    gsd = gs[2, :].subgridspec(1, 6, wspace=0.03)
    axes = panel_examples(fig, gsd, cams)
    for ax, s in [(ax_a, "a"), (ax_b, "b"), (ax_c, "c"), (ax_e, "d"), (axes[0], "e")]:
        ps.letter(fig, ax, s)
    ps.OUT = OUT
    ps.save(fig, "fig_mri_cnn_hardware")
    json.dump({k: {"logit": v["logit"], "hardware_levels": v["hw"]} for k, v in cams.items()},
              open(OUT / "fig_examples.json", "w"), indent=1)


if __name__ == "__main__":
    main()
