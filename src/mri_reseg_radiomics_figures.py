"""Figure for the segmentation audits (amendments 3 and 4; style: docs/figure_spec.md).

Output: results/mri_dl/fig_mri_segmentation_audit.{pdf,png}
(a) roughness index AUROC, dataset mask vs uniform re-segmentation;
(b) convolutional network, mask-only and cord-only inputs with each mask;
(c) radiomics (automated learner selection), feature groups by mask.
Filled: dataset mask. Open: uniform re-segmentation. All subject-level AUROC with 95% bootstrap CI.
"""
from pathlib import Path
import json, sys

sys.path.insert(0, str(Path(__file__).parent))
import paper_style as ps
from paper_style import C, DOUBLE

ROOT = Path(__file__).resolve().parents[1]
DL = ROOT / "results" / "mri_dl"
RAD = ROOT / "results" / "mri_radiomics"
COMPS = [("SCI vs Control", "SCI vs control", C["control"], "o"),
         ("SCI vs CSM", "SCI vs CSM", C["csm"], "s"),
         ("SCI vs CSM, hardware-positive only", "SCI vs CSM,\nhardware-positive", C["sci"], "^")]


def pair(ax, x, a, b, color, m, dx=0.16):
    for xx, v, filled in [(x - dx, a, True), (x + dx, b, False)]:
        if v is None:
            continue
        ps.ci(ax, xx, *v["ci95"], color=color)
        ax.plot(xx, v["auroc"], m, color=color, mfc=color if filled else "white", mec=color, ms=ps.MS, zorder=3)


def axes_common(ax, xt, xl, xmax):
    ax.axhline(0.5, color=C["ink2"], lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.set_xticks(xt, xl, fontsize=6.5)
    ax.set_xlim(-0.6, xmax)
    ax.set_ylim(0.1, 1.04)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Subject-level AUROC (95% CI)")
    ps.hgrid(ax)


def panel_rough(ax, diag):
    r = diag["roughness_auroc"]
    for i, (k, lab, col, m) in enumerate(COMPS):
        pair(ax, i, r[k]["rough_old"], r[k]["rough_new"], col, m)
    axes_common(ax, range(3), [c[1] for c in COMPS], 2.6)
    ps.subhead(ax, "Mask roughness index")


def cnn_block(a3, task, cond):
    d = a3["discrimination"][task] if task else None
    return d[cond], d[f"{cond}_sct"]


def panel_cnn(ax, a3):
    sens = a3["sensitivity_sci_csm"]["hardware_positive_only"]
    xt, xl = [], []
    for g, (cond, name) in enumerate([("mask_only", "Mask\nonly"), ("cord_only_const", "Cord\nonly")]):
        for i, (k, lab, col, m) in enumerate(COMPS):
            x = g * 3.6 + i
            if i < 2:
                a, b = cnn_block(a3, ["sci_control", "sci_csm"][i], cond)
            else:
                a, b = sens[cond], sens[f"{cond}_sct"]
            pair(ax, x, a, b, col, m)
        xt.append(g * 3.6 + 1)
        xl.append(name)
    ax.axvline(2.8, color=C["grid"], lw=0.6)
    axes_common(ax, xt, xl, 6.2)
    ps.subhead(ax, "Convolutional network")


def panel_rad(ax, rad):
    d = rad["discrimination"]["auto"]
    groups = [("all", "All"), ("shape", "Shape"), ("noshape", "No\nshape"), ("nohw", "Hardware\nlevels\nremoved")]
    xt, xl = [], []
    for g, (grp, name) in enumerate(groups):
        for i, (k, lab, col, m) in enumerate(COMPS):
            x = g * 3.6 + i
            kk = k.replace("Control", "control")
            pair(ax, x, d[kk].get(f"rad_ds_{grp}"), d[kk].get(f"rad_sct_{grp}"), col, m)
        xt.append(g * 3.6 + 1)
        xl.append(name)
    for v in (2.8, 6.4, 10.0):
        ax.axvline(v, color=C["grid"], lw=0.6)
    axes_common(ax, xt, xl, 13.4)
    ps.subhead(ax, "Radiomics, T1 + T2 features")


def main():
    diag = json.loads((DL / "reseg_diagnostics.json").read_text())
    a3 = json.loads((DL / "mri_dl_results.json").read_text())["amendment3_exploratory"]
    rad = json.loads((RAD / "radiomics_results.json").read_text())
    fig = ps.figure(DOUBLE, 120)
    gs = fig.add_gridspec(2, 2, width_ratios=[0.8, 1.2], height_ratios=[1, 1])
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])
    panel_rough(ax_a, diag)
    panel_cnn(ax_b, a3)
    panel_rad(ax_c, rad)
    for k, lab, col, m in COMPS:
        ax_b.plot([], [], m, color=col, ms=ps.MS, label=lab.replace("\n", " "))
    ax_b.plot([], [], "o", color=C["ink2"], ms=ps.MS, label="Dataset mask")
    ax_b.plot([], [], "o", mfc="white", mec=C["ink2"], ms=ps.MS, label="Uniform re-segmentation")
    ax_b.legend(loc="lower right", ncol=2, handletextpad=0.3, columnspacing=1.0)
    for ax, s in [(ax_a, "a"), (ax_b, "b"), (ax_c, "c")]:
        ps.letter(fig, ax, s)
    ps.OUT = DL
    ps.save(fig, "fig_mri_segmentation_audit")


if __name__ == "__main__":
    main()
