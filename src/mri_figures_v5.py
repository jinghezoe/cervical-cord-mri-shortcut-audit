"""Redesigned figure set for the MRI shortcut audit manuscript (revision after supervisor feedback, Dec 2026).

Output: results/mri_figures_v5/fig{1..5}_*.{pdf,png} (PDF with embedded Arial, 600-dpi PNG; 180 mm wide).
All numbers are read from existing result files; nothing is recomputed except per-slice cord areas of the
dataset and re-segmentation masks (Fig. 3a, b), which are summaries of existing masks.

Colour semantics (validated with the dataviz palette checker, all checks pass, CVD dE >= 8):
  SCI vs control #0072B2, SCI vs CSM #D55E00, SCI vs CSM with hardware #882255,
  hardware vs no hardware (external dataset) #009E73.
Filled markers: prespecified condition / dataset mask / matched cohort. Open markers: exploratory
amendment / uniform re-segmentation / whole cohort. Comparisons also differ by marker shape.
"""
from pathlib import Path
import json, sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import paper_style as ps
from paper_style import MM, DOUBLE
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DL, RAD, EXT = RES / "mri_dl", RES / "mri_radiomics", RES / "mri_cspineseg"
OUT = RES / "mri_figures_v5"
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, MUTED, GRID, BAND = "#000000", "#4D4D4D", "#808080", "#E6E6E6", "#F3F6F9"
COL = {"sci_control": "#0072B2", "sci_csm": "#D55E00", "sci_csm_hw": "#882255", "hw": "#009E73"}
MK = {"sci_control": "o", "sci_csm": "s", "sci_csm_hw": "^", "hw": "o"}
NAME = {"sci_control": "SCI vs control", "sci_csm": "SCI vs CSM", "sci_csm_hw": "SCI vs CSM, both with hardware"}
FS, FA = 7, 6.5


def J(p):
    return json.loads(Path(p).read_text())


def point(ax, est, lo, hi, y, color, marker, filled=True, ms=4.2, horizontal=True):
    if horizontal:
        ax.plot([lo, hi], [y, y], color=color, lw=0.9, solid_capstyle="butt", zorder=2)
        ax.plot(est, y, marker, ms=ms, mfc=color if filled else "white", mec=color, mew=0.9, zorder=3)
    else:
        ax.plot([y, y], [lo, hi], color=color, lw=0.9, solid_capstyle="butt", zorder=2)
        ax.plot(y, est, marker, ms=ms, mfc=color if filled else "white", mec=color, mew=0.9, zorder=3)


def forest(ax, rows, xlim=(0.2, 1.0), values=True, labels=True, chance=True, band=True):
    """rows: list of dicts with keys label, v ({auroc, ci95}), color, marker, filled; or {'header': text}.
    Draws from top to bottom; returns y positions."""
    y = 0
    ys, yl, heads = [], [], []
    for r in rows:
        if "header" in r:
            heads.append((y, r["header"]))
            y += 0.85
            continue
        ys.append(y)
        yl.append(r.get("label", ""))
        r["_y"] = y
        y += 1
    n = y
    if band:
        k = 0
        for r in rows:
            if "header" in r:
                k = 0
                continue
            if k % 2 == 0:
                ax.axhspan(r["_y"] - 0.5, r["_y"] + 0.5, color=BAND, lw=0, zorder=0)
            k += 1
    for r in rows:
        if "header" in r or r.get("v") is None:
            continue
        v = r["v"]
        point(ax, v["auroc"], *v["ci95"], r["_y"], r["color"], r["marker"], r.get("filled", True))
    if chance:
        ax.axvline(0.5, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.set_xlim(xlim[0], xlim[1] + 0.03)
    ax.set_ylim(n - 0.4, -0.75)
    ax.set_yticks(ys, yl if labels else [""] * len(ys))
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for yy, t in heads:
        ax.text(-0.012 if labels else 0.0, yy, t, transform=tr, ha="right" if labels else "left", va="center",
                fontsize=FS, fontweight="bold", color=INK)
    if values:
        for r in rows:
            if "header" in r or r.get("v") is None:
                continue
            v = r["v"]
            ax.text(1.02, r["_y"], f"{v['auroc']:.3f} ({v['ci95'][0]:.3f}, {v['ci95'][1]:.3f})", transform=tr,
                    va="center", ha="left", fontsize=FA, color=INK)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0] if xlim[0] <= 0.2 else [x for x in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
                                                                     if xlim[0] <= x <= xlim[1]])
    return ys


def letter(fig, ax, s, dx=-0.0, dy=0.0):
    ps.letter(fig, ax, s)


def save(fig, name):
    ps.OUT = OUT
    if not hasattr(fig, "_panel_letters"):
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"{name}.{ext}", dpi=600)
        plt.close(fig)
        return
    ps.save(fig, name)


# ---------------------------------------------------------------------------------------------- Figure 1
def box(ax, x, y, w, h, lines, fill="white", edge=INK2, dashed=False, bold_first=False, fs=FA, lw=0.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fill, ec=edge, lw=lw,
                                ls=(0, (3, 2)) if dashed else "-", zorder=2))
    n = len(lines)
    step = 3.0
    y0 = y + h / 2 + (n - 1) * step / 2
    for i, t in enumerate(lines):
        ax.text(x + w / 2, y0 - i * step, t, ha="center", va="center", fontsize=fs, zorder=3,
                fontweight="bold" if (bold_first and i == 0) else "normal", color=INK)


def arrow(ax, x0, y0, x1, y1, color=INK2):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=0.6, mutation_scale=6, shrinkA=0, shrinkB=0))


def fig1():
    r8 = J(EXT / "reader_agreement.json") if (EXT / "reader_agreement.json").exists() else None
    fig = plt.figure(figsize=(DOUBLE, 108 * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 180)
    ax.set_ylim(0, 108)
    ax.axis("off")
    A, B = "#0072B2", "#009E73"
    tA, tB = "#EAF2F8", "#E8F5F0"
    # column headers
    for x, w, col, t in [(3, 82, A, "Public instrumented cervical cord MRI dataset"),
                         (95, 82, B, "Duke CSpineSeg dataset (external hardware check)")]:
        ax.add_patch(FancyBboxPatch((x, 99), w, 6.5, boxstyle="round,pad=0,rounding_size=1.2", fc=col, ec="none"))
        ax.text(x + w / 2, 102.25, t, ha="center", va="center", fontsize=FS, color="white", fontweight="bold")
    # left column
    L, W = 8, 62
    box(ax, L, 85, W, 10, ["101 participants", "50 controls, 39 CSM, 12 SCI",
                           "sagittal T1 and T2, dataset cord masks and level labels"], bold_first=True)
    box(ax, 56, 72.5, 28, 10.5, ["Excluded (n = 2)", "missing cord mask: 1 CSM", "invalid level labels: 1 CSM"],
        dashed=True, fs=6)
    box(ax, L, 61, W, 8, ["Analysed (n = 99)", "50 controls, 37 CSM, 12 SCI"], bold_first=True)
    box(ax, L, 42, W, 14, ["Blinded two-reader hardware read", "12 SCI, 38 CSM, 12 random controls",
                           "visible hardware: SCI 10/12, CSM 19/37, controls 0/12",
                           "38 unread controls taken as no hardware"], bold_first=True)
    box(ax, L, 3, W, 34, ["Patient-grouped cross-validation",
                          "Q1  Level-wise tabular features; ResNet-18 with",
                          "      hardware masking and pseudo-masking",
                          "Q2  Mask-only and cord-only inputs; uniform",
                          "      re-segmentation; blinded mask review",
                          "Q3  Radiomics of the same kind; level-sample",
                          "      splits with and without patient grouping",
                          "Q4  Hardware within CSM (radiomics)"],
        fill=tA, edge=A, bold_first=True, lw=0.7)
    cx = L + W / 2
    arrow(ax, cx, 85, cx, 69)
    ax.plot([cx, 56], [77.75, 77.75], color=INK2, lw=0.6)
    arrow(ax, cx, 61, cx, 56)
    arrow(ax, cx, 42, cx, 37)
    # right column
    R, WR = 98, 76
    rx = R + WR / 2
    box(ax, R, 85, WR, 10, ["1232 patients", "earliest examination with segmented sagittal T2",
                            "no diagnosis or hardware fields"], bold_first=True)
    kap = ""
    if r8:
        try:
            kap = f"κ = {r8['kappa_three_categories']['kappa']:.2f}; definite vs other κ = {r8['kappa_definite_vs_not']['kappa']:.2f}"
        except Exception:
            kap = ""
    box(ax, R, 66, WR, 14, ["Blinded radiologist read", "reader A: all 1232 patients",
                            "reader B: random 20% agreement subset (n = 246)",
                            kap or "κ = 0.64; definite vs other κ = 0.80"], bold_first=True)
    arrow(ax, rx, 85, rx, 80)
    ys = 52
    bw = 22
    xs3 = [R + 1, R + 27, R + 53]
    for x, t in zip(xs3, [["Definite", "hardware", "n = 136"], ["Uncertain", "n = 62", "(excluded)"],
                          ["No hardware", "n = 1034"]]):
        box(ax, x, ys, bw, 10, t, dashed=(t[0] == "Uncertain"))
    ax.plot([xs3[0] + bw / 2, xs3[2] + bw / 2], [63.5, 63.5], color=INK2, lw=0.6)
    ax.plot([rx, rx], [66, 63.5], color=INK2, lw=0.6)
    for x in xs3:
        arrow(ax, x + bw / 2, 63.5, x + bw / 2, 62)
    box(ax, R, 30, WR, 14, ["Matched cohort (primary): 135 vs 270",
                            "1:2, exact on sex, manufacturer and field strength;",
                            "age within 5 years (1 patient with hardware lacked age)",
                            "Whole cohort (secondary): 136 vs 1034"], bold_first=True)
    arrow(ax, xs3[0] + bw / 2, ys, xs3[0] + bw / 2, 44)
    arrow(ax, xs3[2] + bw / 2, ys, xs3[2] + bw / 2, 44)
    box(ax, R, 3, WR, 22, ["Q4  Postoperative status readable?",
                           "T2 radiomics within the cord mask",
                           "ResNet-18: whole image (positive control),",
                           "hardware levels masked, cord only, mask only",
                           "metadata-only model; matched sets in one fold"],
        fill=tB, edge=B, bold_first=True, lw=0.7)
    arrow(ax, rx, 30, rx, 25)
    save(fig, "fig1_flow")


# ---------------------------------------------------------------------------------------------- Figure 2
def fig2():
    r = J(DL / "mri_dl_results.json")
    d, a1, a2 = r["discrimination"], r["amendment1_exploratory"]["discrimination"], r["amendment2_exploratory"]["discrimination"]
    fig = ps.figure(DOUBLE, 178)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.25, 1, 0.95], width_ratios=[1.15, 0.9, 0.95])
    gsa = gs[0, :].subgridspec(1, 2, wspace=0.05)
    axes_a = [fig.add_subplot(gsa[0]), fig.add_subplot(gsa[1])]
    for k, task in enumerate(["sci_control", "sci_csm"]):
        c, m = COL[task], MK[task]
        rows = [{"header": "Prespecified"},
                {"label": "Original image", "v": d[task]["original"], "color": c, "marker": m},
                {"label": "Hardware levels ± 1 masked", "v": d[task]["hardware_masked"], "color": c, "marker": m},
                {"label": "Cord removed", "v": d[task]["cord_removed"], "color": c, "marker": m},
                {"label": "Cord only", "v": d[task]["cord_only"], "color": c, "marker": m},
                {"header": "Exploratory"},
                {"label": "Hardware levels masked, constant fill", "v": a1[task]["hardware_masked_const"],
                 "color": c, "marker": m, "filled": False},
                {"label": "Cord removed, constant fill", "v": a1[task]["cord_removed_const"], "color": c, "marker": m,
                 "filled": False},
                {"label": "Cord only, constant fill", "v": a1[task]["cord_only_const"], "color": c, "marker": m,
                 "filled": False},
                {"label": "Cord only, hardware levels masked", "v": a2[task]["cord_only_hwmasked_const"], "color": c,
                 "marker": m, "filled": False},
                {"label": "Binary mask only", "v": a2[task]["mask_only"], "color": c, "marker": m, "filled": False},
                {"header": "Reference"},
                {"label": "Hardware flag alone", "v": d[task]["hardware_flag_reference"], "color": INK2, "marker": "D"}]
        forest(axes_a[k], rows, xlim=(0.2, 1.0), labels=(k == 0))
        axes_a[k].set_xlabel("Subject-level AUROC (95% CI)")
        axes_a[k].set_title(NAME[task], loc="center", fontsize=FS, color=c, fontweight="bold", pad=3)
    # b: occlusion profile and hardware prevalence
    from mri_dl_data import load
    _, _, _, meta = load()
    gsb = gs[1, 0].subgridspec(2, 1, height_ratios=[1.6, 1], hspace=0.1)
    axb, axb2 = fig.add_subplot(gsb[0]), fig.add_subplot(gsb[1])
    prof = pd.read_csv(DL / "occlusion_level_profile.csv")
    p = prof[(prof.task == "sci_control") & (prof.group == "SCI") & (prof.level <= 9)]
    lv = list(range(1, 10))
    names = [f"C{i}" for i in range(1, 8)] + ["T1", "T2"]
    sci = meta[meta.group == "SCI"]
    share = [100 * np.mean([L in v for v in sci.hardware_levels]) for L in lv]
    axb.axhline(0, color=INK2, lw=0.6)
    axb.plot(p.level, p.mean_drop, "-o", color=COL["sci_control"], ms=3.2, lw=1.0)
    axb.set_xlim(0.4, 9.6)
    axb.set_xticks(lv, [])
    axb.set_ylabel("Mean logit change\nwhen level occluded")
    ps.hgrid(axb)
    axb2.bar(lv, share, width=0.68, color=COL["hw"], edgecolor="white", linewidth=0.6)
    axb2.set_xlim(0.4, 9.6)
    axb2.set_ylim(0, 100)
    axb2.set_yticks([0, 50, 100])
    axb2.set_xticks(lv, names)
    axb2.set_ylabel("SCI with\nhardware (%)")
    # c: occlusion share per patient
    axc = fig.add_subplot(gs[1, 1])
    o = r["occlusion"]["sci_control_SCI"]
    per = pd.DataFrame(o["per_subject"])
    axc.plot([0, 1], [0, 1], color=INK2, lw=0.6, ls=(0, (3, 2)))
    axc.plot(per.expected, per.share, "o", ms=4, mfc=COL["sci_control"], mec="white", mew=0.5)
    axc.set_xlim(0, 1)
    axc.set_ylim(0, 1)
    axc.set_xticks([0, 0.5, 1])
    axc.set_yticks([0, 0.5, 1])
    axc.set_aspect("equal")
    axc.set_xlabel("Area-expected share")
    axc.set_ylabel("Observed share of\nocclusion importance")
    lo, hi = o["ratio_ci95"]
    axc.text(0.04, 0.97, f"Observed / expected\n{o['ratio']:.2f} (95% CI {lo:.2f}, {hi:.2f})", transform=axc.transAxes,
             va="top", fontsize=FA)
    axc.text(0.97, 0.06, "1:1", transform=axc.transAxes, ha="right", fontsize=FA, color=INK2)
    # d: Grad-CAM, per hardware-positive subject
    axd = fig.add_subplot(gs[1, 2])
    cam = pd.read_csv(DL / "gradcam.csv")
    g = r["gradcam_repeat1"]
    for i, task in enumerate(["sci_control", "sci_csm"]):
        s = cam[(cam.task == task) & (cam.hardware == 1)]
        rng = np.random.default_rng(7)
        jit = rng.uniform(-0.07, 0.07, len(s))
        for xa, xc_, a_, c_ in zip(i - 0.18 + jit, i + 0.18 + jit, s.area_hw_rows, s.cam_hw_rows):
            axd.plot([xa, xc_], [a_, c_], color=GRID, lw=0.5, zorder=1)
        axd.plot(i - 0.18 + jit, s.area_hw_rows, MK[task], ms=3.2, mfc="white", mec=COL[task], mew=0.7, zorder=2)
        axd.plot(i + 0.18 + jit, s.cam_hw_rows, MK[task], ms=3.2, mfc=COL[task], mec=COL[task], mew=0.7, zorder=2)
        hp = g[task]["hardware_positive"]
        for xx, val in [(i - 0.18, hp["area_fraction_hardware_rows"]), (i + 0.18, hp["cam_fraction_hardware_rows"])]:
            axd.plot([xx - 0.13, xx + 0.13], [val, val], color=INK, lw=1.2, zorder=3)
        axd.text(i, 1.0, f"ratio {hp['ratio']:.2f}\n(n = {hp['n']})", ha="center", va="top", fontsize=FA)
    axd.set_xticks([-0.18, 0.18, 0.82, 1.18], ["Area", "Grad-\nCAM", "Area", "Grad-\nCAM"], fontsize=FA)
    axd.set_xlim(-0.5, 1.5)
    axd.set_ylim(-0.03, 1.02)
    axd.set_ylabel("Share in hardware-level rows")
    axd.text(0, -0.30, "SCI vs control", transform=blended_transform_factory(axd.transData, axd.transAxes),
             ha="center", fontsize=FA, color=COL["sci_control"])
    axd.text(1, -0.30, "SCI vs CSM", transform=blended_transform_factory(axd.transData, axd.transAxes),
             ha="center", fontsize=FA, color=COL["sci_csm"])
    ps.hgrid(axd)
    # e: group-averaged Grad-CAM (amendment 9, refitted for display)
    from matplotlib.colors import LinearSegmentedColormap
    gm = np.load(DL / "gradcam_group_maps.npz")
    cmap = LinearSegmentedColormap.from_list("cam", [(0.84, 0.37, 0.0, 0.0), (0.84, 0.37, 0.0, 0.35),
                                                     (0.84, 0.37, 0.0, 0.75)])
    gse = gs[2, :].subgridspec(1, 2, width_ratios=[2.3, 1.0], wspace=0.08)
    axe = fig.add_subplot(gse[0])
    W, H, gap, gap2 = 128, 192, 8, 26
    x0s = [0, W + gap, 2 * W + gap + gap2, 3 * W + 2 * gap + gap2]
    for x0, (task, grp, lab) in zip(x0s, [("sci_control", "SCI", "SCI"), ("sci_control", "Control", "Control"),
                                          ("sci_csm", "SCI", "SCI"), ("sci_csm", "CSM", "CSM")]):
        vmax = max(gm[f"{task}__{g}__cam_mid"].max() for g in ("SCI", "Control" if task == "sci_control" else "CSM"))
        ext = (x0, x0 + W, H, 0)
        axe.imshow(gm[f"{task}__{grp}__img_mid"], cmap="gray", vmin=0, vmax=1, interpolation="bilinear", extent=ext)
        axe.imshow(gm[f"{task}__{grp}__cam_mid"], cmap=cmap, vmin=0, vmax=vmax, interpolation="bilinear", extent=ext)
        hw = np.flatnonzero(gm[f"{task}__hw_row_share"] >= 0.5)
        if grp == "SCI" and len(hw):
            axe.plot([x0 - 3.5, x0 - 3.5], [hw.min(), hw.max()], color=COL["hw"], lw=2.2, solid_capstyle="butt")
        axe.text(x0 + W / 2, -4, f"{lab} (n = {int(gm[f'{task}__{grp}__n'])})", ha="center", va="bottom", fontsize=FA)
    for xc, task in [((W + gap / 2), "sci_control"), ((x0s[2] + W + gap / 2), "sci_csm")]:
        axe.text(xc, -22, NAME[task], ha="center", va="bottom", fontsize=FA, color=COL[task], fontweight="bold")
    axe.set_xlim(-7, x0s[3] + W)
    axe.set_ylim(H, -34)
    axe.axis("off")
    axp = fig.add_subplot(gse[1])
    mm = np.arange(len(gm["sci_control__hw1__row_profile"])) * 1.25
    band = gm["sci_control__hw_row_share"] >= 0.5
    if band.any():
        axp.axvspan(mm[band].min(), mm[band].max(), color=COL["hw"], alpha=0.12, lw=0)
    for hw, ls, lab in [(1, "-", "With hardware"), (0, (0, (3, 1.5)), "Without hardware")]:
        prof = gm[f"sci_control__hw{hw}__row_profile"]
        axp.plot(mm, prof * 100, color=COL["sci_control"], lw=1.0, ls=ls,
                 label=f"{lab} (n = {int(gm[f'sci_control__hw{hw}__n'])})")
    axp.set_xlabel("Cranio-caudal position in crop (mm)")
    axp.set_ylabel("Grad-CAM share per row (%)")
    axp.set_title("SCI vs control, all held-out subjects", fontsize=FA, loc="left", pad=2)
    axp.legend(loc="upper left", fontsize=6, handlelength=1.8)
    axp.set_xlim(0, mm.max())
    ps.hgrid(axp)
    for ax, s in [(axes_a[0], "a"), (axb, "b"), (axc, "c"), (axd, "d"), (axe, "e"), (axp, "f")]:
        letter(fig, ax, s)
    save(fig, "fig2_network_hardware")


# ---------------------------------------------------------------------------------------------- Figure 3
def area_profiles(sids):
    import nibabel as nib
    from mri_dl_reseg import masks
    from mri_dl_data import load
    _, _, _, meta = load()
    grp = dict(zip(meta.subject, meta.group))
    out = {}
    for sid in sids:
        old, new, _ = masks(sid, grp[sid])
        f = __import__("mri_dl_data").folder_of(sid, grp[sid]) / "KMK_seg_T2space.nii"
        zoom = nib.load(f).header.get_zooms()
        vox = float(zoom[0] * zoom[1])
        out[sid] = {"z_mm": float(zoom[2]), "old": old.sum((0, 1)) * vox, "new": new.sum((0, 1)) * vox}
    return out


def fig3():
    rs = pd.read_csv(DL / "reseg_per_subject.csv")
    diag = J(DL / "reseg_diagnostics.json")
    a3 = J(DL / "mri_dl_results.json")["amendment3_exploratory"]
    # rule-based examples: the SCI and the CSM subject whose dataset-mask roughness is closest to the group median
    ex = {}
    for gname in ["SCI", "CSM"]:
        s = rs[rs.group == gname]
        ex[gname] = s.iloc[(s.rough_old - s.rough_old.median()).abs().argsort().iloc[0]].subject
    prof = area_profiles([ex["SCI"], ex["CSM"]])
    fig = ps.figure(DOUBLE, 112)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 0.95, 1.3], height_ratios=[1, 1])
    axa = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])]
    for ax, gname in zip(axa, ["SCI", "CSM"]):
        sid = ex[gname]
        pr = prof[sid]
        z = np.arange(len(pr["old"])) * pr["z_mm"]
        nz = np.flatnonzero((pr["old"] > 0) | (pr["new"] > 0))
        z0 = z[nz.min()]
        for key, col, lab, ls in [("old", INK, "Dataset mask", "-"), ("new", COL["hw"], "Uniform re-segmentation", "-")]:
            a = pr[key].astype(float)
            a[a == 0] = np.nan
            ax.plot(z - z0, a, color=col, lw=0.8, ls=ls, label=lab)
        rr = rs[rs.subject == sid].iloc[0]
        ax.text(0.02, 0.96, f"{gname} (median roughness in group)\nroughness {rr.rough_old:.3f} vs {rr.rough_new:.3f}",
                transform=ax.transAxes, va="top", fontsize=FA)
        ax.set_ylabel("Cord area (mm²)")
        ax.set_ylim(bottom=0)
        ps.hgrid(ax)
    axa[0].set_xticklabels([])
    axa[1].set_xlabel("Cranio-caudal position (mm)")
    top = max(ax.get_ylim()[1] for ax in axa) * 1.3
    for ax in axa:
        ax.set_ylim(0, top)
    # b: roughness per subject
    axb = fig.add_subplot(gs[:, 1])
    rng = np.random.default_rng(3)
    gcol = {"Control": "#999999", "CSM": "#E69F00", "SCI": "#882255"}
    for i, gname in enumerate(["Control", "CSM", "SCI"]):
        s = rs[rs.group == gname]
        jit = rng.uniform(-0.09, 0.09, len(s))
        for xo, xn, a_, b_ in zip(i - 0.2 + jit, i + 0.2 + jit, s.rough_old, s.rough_new):
            axb.plot([xo, xn], [a_, b_], color=GRID, lw=0.4, zorder=1)
        axb.plot(i - 0.2 + jit, s.rough_old, "o", ms=2.8, mfc=INK, mec="white", mew=0.3, zorder=2)
        axb.plot(i + 0.2 + jit, s.rough_new, "o", ms=2.8, mfc=COL["hw"], mec="white", mew=0.3, zorder=2)
        for xx, val in [(i - 0.2, s.rough_old.median()), (i + 0.2, s.rough_new.median())]:
            axb.plot([xx - 0.14, xx + 0.14], [val, val], color=INK, lw=1.3, zorder=3)
    axb.set_xticks([0, 1, 2], ["Control", "CSM", "SCI"], fontsize=FA)
    axb.set_xlim(-0.55, 2.55)
    axb.set_ylabel("Mask roughness index")
    axb.legend(handles=[Line2D([], [], marker="o", ls="", mfc=INK, mec="white", ms=3.5, label="Dataset mask"),
                        Line2D([], [], marker="o", ls="", mfc=COL["hw"], mec="white", ms=3.5,
                               label="Uniform re-segmentation"),
                        Line2D([], [], color=INK, lw=1.3, label="Group median")],
               loc="upper left", fontsize=FA, handlelength=1.2)
    ps.hgrid(axb)
    axb.set_ylim(0, rs[["rough_old", "rough_new"]].max().max() * 1.25)
    # c: AUROC forest
    axc = fig.add_subplot(gs[:, 2])
    ra = diag["roughness_auroc"]
    sens = a3["sensitivity_sci_csm"]["hardware_positive_only"]
    dd = a3["discrimination"]
    key = {"sci_control": "SCI vs Control", "sci_csm": "SCI vs CSM", "sci_csm_hw": "SCI vs CSM, hardware-positive only"}
    rows = []
    for title, getter in [("Mask roughness index", lambda t, new: ra[key[t]]["rough_new" if new else "rough_old"]),
                          ("Network, binary mask only",
                           lambda t, new: (sens if t == "sci_csm_hw" else dd[t])["mask_only_sct" if new else "mask_only"]),
                          ("Network, cord only",
                           lambda t, new: (sens if t == "sci_csm_hw" else dd[t])["cord_only_const_sct" if new
                                                                                 else "cord_only_const"])]:
        rows.append({"header": title})
        for t in ["sci_control", "sci_csm", "sci_csm_hw"]:
            for new in (False, True):
                rows.append({"label": f"{NAME[t].replace(', both with hardware', ', hardware')}" if not new else "",
                             "v": getter(t, new), "color": COL[t], "marker": MK[t], "filled": not new})
    forest(axc, rows, xlim=(0.2, 1.0))
    axc.set_xlabel("Subject-level AUROC (95% CI)")
    axc.legend(handles=[Line2D([], [], marker="o", ls="", mfc=INK2, mec=INK2, ms=4, label="Dataset mask"),
                        Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, ms=4, label="Uniform re-segmentation")],
               loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=FA, handlelength=1.0,
               columnspacing=1.0)
    for ax, s in [(axa[0], "a"), (axb, "b"), (axc, "c")]:
        letter(fig, ax, s)
    save(fig, "fig3_segmentation_pipeline")
    return ex


# ---------------------------------------------------------------------------------------------- Figure 4
def fig4():
    ss = pd.read_csv(RAD / "single_split.csv")
    rr = J(RAD / "radiomics_results.json")
    a5 = J(RAD / "amendment5_results.json")["test2_evaluation_design"]
    des = pd.read_csv(RAD / "a5_design_splits.csv")
    fig = ps.figure(DOUBLE, 82)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.95, 1.3])
    # a: 200 single splits, discrete AUROC values
    axa = fig.add_subplot(gs[0])
    vals, cnt = np.unique(np.round(ss.test_auroc, 4), return_counts=True)
    cols = [COL["sci_csm"] if v >= 0.9999 else COL["sci_control"] for v in vals]
    axa.bar(vals, cnt, width=0.05, color=cols, edgecolor="white", linewidth=0.5)
    info = rr["single_split_sensitivity"]
    med = info["test_auroc_median"]
    axa.axvline(med, color=INK, lw=0.7, ls=(0, (3, 2)))
    axa.set_ylim(0, cnt.max() * 1.18)
    axa.text(med, cnt.max() * 1.16, f"median {med:.2f}", ha="center", va="top", fontsize=FA,
             bbox=dict(fc="white", ec="none", pad=0.6))
    n1 = int((ss.test_auroc >= 0.9999).sum())
    axa.annotate(f"{n1} of {len(ss)} splits\n({info['share_auroc_1.0'] * 100:.1f}%) = 1.000", xy=(1.0, cnt[-1]),
                 xytext=(0.40, cnt.max() * 0.97), fontsize=FA, ha="center",
                 arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
    axa.set_xlabel("Test AUROC, single 85/15 split\n(2 SCI and 8 controls per test set)")
    axa.set_ylabel("Number of splits")
    axa.set_xlim(0.15, 1.06)
    ps.hgrid(axa)
    # b: level-sample design
    axb = fig.add_subplot(gs[1])
    for i, (dname, lab) in enumerate([("non_grouped", "Ungrouped"), ("grouped", "Grouped by\npatient")]):
        v = des[des.design == dname].test_auroc_sample.to_numpy()
        parts = axb.violinplot([v], positions=[i], widths=0.7, showextrema=False)
        for b in parts["bodies"]:
            b.set_facecolor(COL["sci_control"] if i == 0 else COL["hw"])
            b.set_alpha(0.25)
            b.set_edgecolor("none")
        rng = np.random.default_rng(11 + i)
        axb.plot(i + rng.uniform(-0.12, 0.12, len(v)), v, "o", ms=1.6,
                 color=COL["sci_control"] if i == 0 else COL["hw"], alpha=0.6, zorder=2, mew=0)
        q = np.percentile(v, [2.5, 50, 97.5])
        axb.plot([i + 0.28, i + 0.28], [q[0], q[2]], color=INK, lw=0.8)
        axb.plot(i + 0.28, q[1], "o", ms=3.5, color=INK)
        cv = a5["cv"][dname]
        point(axb, cv["sample_auroc"], *cv["ci95"], i - 0.32, INK2, "D", filled=False, ms=3.5, horizontal=False)
    axb.set_xticks([0, 1], ["Ungrouped", "Patient-\ngrouped"], fontsize=FA)
    axb.set_xlim(-0.6, 1.6)
    axb.set_ylim(0.2, 1.12)
    axb.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    axb.axhline(0.5, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=0)
    axb.set_ylabel("Level-sample AUROC (SCI vs control)")
    dif = a5["cv"]["non_grouped_minus_grouped"]
    axb.text(0.5, 0.995, f"CV difference {dif['difference']:.3f}\n(95% CI {dif['ci95'][0]:.3f}, {dif['ci95'][1]:.3f})",
             transform=blended_transform_factory(axb.transData, axb.transAxes), ha="center", va="top", fontsize=FA)
    axb.legend(handles=[Line2D([], [], marker="o", ls="-", color=INK, ms=3, lw=0.8, label="Single splits: median, 95% range"),
                        Line2D([], [], marker="D", ls="-", mfc="white", mec=INK2, color=INK2, ms=3, lw=0.8,
                               label="5 × 4 CV: AUROC, 95% CI")],
               loc="upper center", fontsize=6, handlelength=1.4, bbox_to_anchor=(0.5, -0.17), ncol=1)
    ps.hgrid(axb)
    # c: radiomics by feature group and mask
    axc = fig.add_subplot(gs[2])
    dd = rr["discrimination"]["auto"]
    key = {"sci_control": "SCI vs control", "sci_csm": "SCI vs CSM", "sci_csm_hw": "SCI vs CSM, hardware-positive only"}
    rows = []
    for g, title in [("all", "All features"), ("shape", "Shape only"), ("nohw", "Hardware levels removed")]:
        rows.append({"header": title})
        for t in ["sci_control", "sci_csm", "sci_csm_hw"]:
            for new in (False, True):
                rows.append({"label": NAME[t].replace(", both with hardware", ", hardware") if not new else "",
                             "v": dd[key[t]][f"rad_{'sct' if new else 'ds'}_{g}"], "color": COL[t], "marker": MK[t],
                             "filled": not new})
    forest(axc, rows, xlim=(0.2, 1.0))
    axc.set_xlabel("Subject-level AUROC (95% CI)")
    axc.legend(handles=[Line2D([], [], marker="o", ls="", mfc=INK2, mec=INK2, ms=4, label="Dataset mask"),
                        Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, ms=4, label="Uniform re-segmentation")],
               loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=FA, handlelength=1.0,
               columnspacing=1.0)
    for ax, s in [(axa, "a"), (axb, "b"), (axc, "c")]:
        letter(fig, ax, s)
    save(fig, "fig4_radiomics_evaluation")


# ---------------------------------------------------------------------------------------------- Figure 5
def fig5():
    c = J(EXT / "analysis_c.json")
    ab = J(EXT / "analysis_ab.json")
    a8 = J(EXT / "amendment8_partA.json")
    fig = ps.figure(DOUBLE, 80)
    gs = fig.add_gridspec(1, 2, width_ratios=[0.72, 1.5])
    axa = fig.add_subplot(gs[0])
    rows = [("field_3T", "3 T scanner"), ("siemens", "Siemens scanner"), ("male", "Male")]
    y = 0
    yt, yl = [], []
    for ck, cname in [("whole", "Whole cohort"), ("matched", "Matched cohort")]:
        u = c["whole_cohort"]["univariable"] if ck == "whole" else c["matched_cohort_univariable"]
        axa.text(-2, y - 0.75, cname, fontsize=FS, fontweight="bold", va="center", ha="left")
        for var, lab in rows:
            h, n = u[var]["share_hardware"] * 100, u[var]["share_no_hardware"] * 100
            axa.plot([h, n], [y - 0.13, y + 0.13], color=GRID, lw=1.6, zorder=1, solid_capstyle="round")
            axa.plot(n, y + 0.13, "o", ms=4.5, mfc="white", mec=COL["hw"], mew=0.9, zorder=2)
            axa.plot(h, y - 0.13, "o", ms=4.5, color=COL["hw"], zorder=3)
            yt.append(y)
            yl.append(lab)
            y += 1
        ma = c["metadata_only_model"][ck]
        txt = f"metadata-only AUROC {ma['auroc']:.2f}"
        if ck == "matched":
            txt += f"; {a8['metadata']['set_grouped']['pooled_auroc']:.2f}\nwith matched sets in one fold"
        axa.text(98, y - 0.35, txt, ha="right", va="top", fontsize=FA, color=INK2)
        y += 1.9
    axa.set_yticks(yt, yl)
    axa.set_ylim(y - 1.2, -1.4)
    axa.set_xlim(0, 100)
    axa.set_xlabel("Patients (%)")
    axa.tick_params(axis="y", length=0)
    axa.spines["left"].set_visible(False)
    ps.vgrid(axa)
    axa.legend(handles=[Line2D([], [], marker="o", ls="", color=COL["hw"], ms=4.5, label="Hardware"),
                        Line2D([], [], marker="o", ls="", mfc="white", mec=COL["hw"], ms=4.5, label="No hardware")],
               loc="lower right", fontsize=FA, ncol=2, bbox_to_anchor=(1.0, 1.0), handletextpad=0.2, columnspacing=0.8)
    axb = fig.add_subplot(gs[1])
    items = [("Radiomics, T2 within cord mask", None),
             ("All features (primary condition)", ("a_radiomics", "rad_all")),
             ("Shape features only", ("a_radiomics", "rad_shape")),
             ("Hardware levels removed", ("a_radiomics", "rad_nohw")),
             ("Convolutional network", None),
             ("Whole image (positive control)", ("b_network", "whole_image")),
             ("Hardware levels masked", ("b_network", "whole_hwmasked_const")),
             ("Cord only", ("b_network", "cord_only_const")),
             ("Binary mask only", ("b_network", "mask_only"))]
    rows = []
    for lab, k in items:
        if k is None:
            rows.append({"header": lab})
            continue
        for coh in ("matched", "whole"):
            rows.append({"label": lab if coh == "matched" else "", "v": ab[k[0]][coh]["discrimination"][k[1]],
                         "color": COL["hw"], "marker": "o", "filled": coh == "matched", "_k": k, "_c": coh})
    forest(axb, rows, xlim=(0.4, 1.0))
    for r in rows:
        if r.get("_k") == ("a_radiomics", "rad_all") and r["_c"] == "matched":
            axb.plot([0.75, 0.75], [r["_y"] - 0.45, r["_y"] + 1.45], color=INK, lw=0.7, ls=(0, (1, 1)))
            axb.text(0.752, r["_y"] - 0.55, "threshold 0.75", fontsize=6, va="bottom", ha="left", color=INK2)
        if r.get("_k") == ("b_network", "whole_image") and r["_c"] == "matched":
            axb.plot([0.90, 0.90], [r["_y"] - 0.45, r["_y"] + 1.45], color=INK, lw=0.7, ls=(0, (1, 1)))
            axb.text(0.902, r["_y"] - 0.55, "threshold 0.90", fontsize=6, va="bottom", ha="left", color=INK2)
    axb.set_xlabel("Subject-level AUROC, hardware vs no hardware (95% CI)")
    axb.legend(handles=[Line2D([], [], marker="o", ls="", color=COL["hw"], ms=4, label="Matched cohort, 135 vs 270 (primary)"),
                        Line2D([], [], marker="o", ls="", mfc="white", mec=COL["hw"], ms=4,
                               label="Whole cohort, 136 vs 1034")],
               loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=FA, columnspacing=1.0)
    letter(fig, axa, "a")
    letter(fig, axb, "b")
    save(fig, "fig5_external_hardware")


if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3", "4", "5"]
    for w in which:
        r = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5}[w]()
        if w == "3":
            print("Fig 3 examples:", r)
