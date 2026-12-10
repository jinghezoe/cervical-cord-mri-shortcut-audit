"""Shared style for the v2 paper figures (docs/figure_spec.md, sections 1-2).

Arial 7 pt at final size, Okabe-Ito colours with fixed meaning across all figures,
panel letters placed top-left outside each axes, PDF (Type 42 fonts) + 600-dpi PNG.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "figures_v2"
OUT.mkdir(parents=True, exist_ok=True)

MM = 1 / 25.4
DOUBLE, SINGLE = 180 * MM, 88 * MM

# ---------------------------------------------------------------- colour semantics (spec section 2)
C = {
    "response": "#D55E00", "dr": "#0072B2", "s": "#009E73",
    "incomplete": "#E69F00", "complete": "#56B4E9",
    "registry": "#BDBDBD", "placebo": "#4D4D4D",
    "pooled": "#0072B2", "independent": "#D55E00", "pi": "#DADADA",
    "control": "#999999", "csm": "#E69F00", "sci": "#882255",
    "effect": "#0072B2", "natural": "#BDBDBD",
    "ink": "#000000", "ink2": "#4D4D4D", "tag": "#808080", "grid": "#E6E6E6",
}
MARK = {"response": "o", "dr": "s", "s": "^", "complete": "o", "incomplete": "s"}
SEQ = LinearSegmentedColormap.from_list("blues_trunc", plt.get_cmap("Blues")(np.linspace(0.08, 0.95, 256)))

FS, FS_LEG, FS_ANN, FS_LETTER = 7, 6.5, 6.5, 8


def _font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for n in ("Arial", "Helvetica", "DejaVu Sans"):
        if n in names:
            return n
    return "DejaVu Sans"


FONT = _font()
plt.rcParams.update({
    "font.family": FONT, "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
    "legend.fontsize": FS_LEG, "legend.frameon": False, "legend.handlelength": 1.6, "legend.borderaxespad": 0.3,
    "axes.titlesize": FS, "axes.titleweight": "normal", "axes.titlelocation": "left", "axes.titlepad": 3,
    "axes.linewidth": 0.6, "axes.edgecolor": C["ink2"], "axes.labelcolor": C["ink"], "axes.labelpad": 2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "axes.axisbelow": True,
    "grid.color": C["grid"], "grid.linewidth": 0.4,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.size": 0, "ytick.minor.size": 0,
    "xtick.color": C["ink2"], "ytick.color": C["ink2"], "xtick.labelcolor": C["ink"], "ytick.labelcolor": C["ink"],
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "lines.linewidth": 1.0, "lines.markersize": 3.75, "errorbar.capsize": 0, "patch.linewidth": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "figure.dpi": 150, "savefig.dpi": 600, "figure.facecolor": "white", "savefig.facecolor": "white",
    "hatch.linewidth": 0.6, "hatch.color": C["ink2"],
    "figure.constrained_layout.use": False,
})

LW, CI_LW, MS = 1.0, 0.8, 3.75


def figure(width, height_mm, **kw):
    fig = plt.figure(figsize=(width, height_mm * MM), layout="constrained", **kw)
    fig.get_layout_engine().set(w_pad=2 * MM, h_pad=2 * MM, wspace=0.04, hspace=0.06)
    fig._panel_letters = []
    return fig


def letter(fig, ax, s):
    """Register a panel letter; placed top-left outside the axes' tight bbox at save time."""
    fig._panel_letters.append((ax, s))


def hgrid(ax):
    ax.yaxis.grid(True, color=C["grid"], lw=0.4); ax.set_axisbelow(True)


def vgrid(ax):
    ax.xaxis.grid(True, color=C["grid"], lw=0.4); ax.set_axisbelow(True)


def tag(ax, text="Semi-synthetic"):
    ax.text(1.0, 1.0, text, transform=ax.transAxes, ha="right", va="bottom", fontsize=FS_ANN, color=C["tag"])


def subhead(ax, text):
    ax.set_title(text, loc="left", fontsize=FS, fontweight="normal", pad=3)


def ci(ax, x, lo, hi, y=None, color="k", horizontal=False, **kw):
    if horizontal:
        ax.plot([lo, hi], [y, y], color=color, lw=CI_LW, solid_capstyle="butt", **kw)
    else:
        ax.plot([x, x], [lo, hi], color=color, lw=CI_LW, solid_capstyle="butt", **kw)


def save(fig, name, top_reserve_mm=3.0):
    """Lay out (reserving room above for letters), place panel letters, freeze the layout, write PDF + PNG."""
    h = fig.get_figheight() / MM
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - top_reserve_mm / h))
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    from matplotlib.transforms import Bbox
    pos = []
    for ax, s in fig._panel_letters:
        boxes = [ax.get_tightbbox(r)]
        if ax.get_legend() is not None:
            boxes.append(ax.get_legend().get_window_extent(r))
        bb = Bbox.union(boxes)
        x0, y1 = inv.transform((bb.x0, bb.y1))
        pos.append((ax, s, x0, y1))
    # letters of panels in the same row share the highest baseline
    for ax, s, x0, y1 in pos:
        row = round(ax.get_position().y1, 2)
        y1 = max(q[3] for q in pos if round(q[0].get_position().y1, 2) == row)
        fig.text(max(x0, 0.002), y1 + 0.5 / h, s, fontsize=FS_LETTER, fontweight="bold", ha="left", va="bottom")
    fig.set_layout_engine("none")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600)
    plt.close(fig)
    return OUT / f"{name}.pdf"
