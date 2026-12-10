"""Participant flow for the shortcut audit (style: docs/figure_spec.md).

Output: results/mri_dl/fig_mri_flow.{pdf,png}
Left: public instrumented cervical cord dataset (primary analyses).
Right: Duke CSpineSeg (external hardware check, amendment 6).
Counts are read from the analysis outputs where they exist; the remainder are fixed study facts
(dataset composition, reader assignments) documented in docs/MRI深度学习结果_20261112.md.
"""
from pathlib import Path
import json, sys

sys.path.insert(0, str(Path(__file__).parent))
import paper_style as ps
from paper_style import C, DOUBLE
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "mri_dl"
CS = ROOT / "results" / "mri_cspineseg"
W_BOX = 0.40


def box(ax, x, y, w, h, text, bold_first=False, fill="white"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="square,pad=0", lw=0.6,
                                ec=C["ink2"], fc=fill, zorder=2))
    lines = text.split("\n")
    if bold_first:
        ax.text(x, y + h / 2 - 0.012, lines[0], ha="center", va="top", fontsize=ps.FS, fontweight="bold", zorder=3)
        ax.text(x, y + h / 2 - 0.012 - 0.034, "\n".join(lines[1:]), ha="center", va="top", fontsize=ps.FS_ANN,
                linespacing=1.25, zorder=3)
    else:
        ax.text(x, y, text, ha="center", va="center", fontsize=ps.FS_ANN, linespacing=1.25, zorder=3)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=C["ink2"], mutation_scale=6, shrinkA=0, shrinkB=0),
                zorder=1)


def side(ax, x_from, y, x_box, w, h, text):
    ax.plot([x_from, x_box - w / 2], [y, y], color=C["ink2"], lw=0.6, zorder=1)
    box(ax, x_box, y, w, h, text, fill="#F2F2F2")


def main():
    g = pd.read_csv(ROOT / "results" / "mri_global_features.csv")
    comp = g.groupby("group").size()
    lv = pd.read_csv(ROOT / "results" / "mri_level_features.csv")
    bad_label = sorted(set(lv[lv.level > 19].subject))
    no_mask = sorted(g[g.excluded.fillna("") != ""].subject)
    n_all = int(comp.sum())
    n_an = n_all - len(set(bad_label) | set(no_mask))
    c = json.loads((CS / "analysis_c.json").read_text())
    agr = json.loads((CS / "reader_agreement.json").read_text())
    lab = pd.read_csv(CS / "hardware_labels.csv")
    vc = lab["category"].value_counts()
    n_def, n_unc, n_no = int(vc["definite_hardware"]), int(vc["uncertain"]), int(vc["no_hardware"])
    m = c["matching"]
    n_sub = agr["n_agreement_subset"]
    k3, k2 = agr["kappa_three_categories"]["kappa"], agr["kappa_definite_vs_not"]["kappa"]

    fig = ps.figure(DOUBLE, 100)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # left column: primary dataset
    xl = 0.20
    ax.text(0.02, 0.975, "Public instrumented cervical cord MRI dataset", fontsize=ps.FS, fontweight="bold", va="top")
    box(ax, xl, 0.86, 0.38, 0.09,
        f"{n_all} participants\n{comp['Control']} controls, {comp['CSM']} CSM, {comp['SCI']} SCI\n"
        "sagittal T1 and T2, dataset cord masks and level labels")
    side(ax, xl, 0.735, 0.30, 0.17, 0.085,
         f"Excluded (n = {n_all - n_an})\nmissing cord mask: 1 CSM\ninvalid level labels: 1 CSM")
    arrow(ax, xl, 0.815, xl, 0.655)
    box(ax, xl, 0.61, 0.38, 0.09,
        f"Analysed (n = {n_an})\n{comp['Control']} controls, {comp['CSM'] - 2} CSM, {comp['SCI']} SCI")
    arrow(ax, xl, 0.565, xl, 0.475)
    box(ax, xl, 0.395, 0.38, 0.165,
        "Blinded two-reader hardware review\n12 SCI, 38 CSM, 12 random controls\n"
        "Visible hardware: SCI 10/12, CSM 19/37, controls 0/12\n(38 unread controls taken as no hardware)")
    arrow(ax, xl, 0.3125, xl, 0.255)
    box(ax, xl, 0.145, 0.38, 0.22,
        "Subject-grouped cross-validation\n"
        "Level-wise tabular features (main protocol; amendment 7)\n"
        "ResNet-18 with input manipulations (main protocol;\namendments 1–2)\n"
        "Uniform re-segmentation (amendment 3);\nblinded mask review (amendment 8)\n"
        "Radiomics audit (amendments 4–5)")

    # right column: CSpineSeg
    xr = 0.70
    ax.text(0.52, 0.975, "Duke CSpineSeg (external hardware check, amendment 6)", fontsize=ps.FS,
            fontweight="bold", va="top")
    box(ax, xr, 0.86, 0.40, 0.09,
        f"{len(lab)} patients\nearliest examination with segmented sagittal T2\nno diagnosis or hardware fields")
    arrow(ax, xr, 0.815, xr, 0.705)
    box(ax, xr, 0.645, 0.40, 0.12,
        f"Blinded reader review\nreader A: all {len(lab)} patients\n"
        f"reader B: random 20% agreement subset (n = {n_sub})\n"
        f"κ = {k3:.2f}; definite vs other κ = {k2:.2f}")
    arrow(ax, xr, 0.585, xr, 0.505)
    bw = 0.105
    for dx, t in [(-0.118, f"Definite\nhardware\nn = {n_def}"), (0, f"Uncertain\nn = {n_unc}\n(excluded)"),
                  (0.118, f"No hardware\nn = {n_no}")]:
        box(ax, xr + dx, 0.455, bw, 0.09, t)
    ax.plot([xr - 0.118, xr + 0.118], [0.525, 0.525], color=C["ink2"], lw=0.6, zorder=1)
    for dx in (-0.118, 0.118):
        arrow(ax, xr + dx, 0.525, xr + dx, 0.50)
    ax.plot([xr, xr], [0.525, 0.50], color=C["ink2"], lw=0.6, zorder=1)
    ax.plot([xr - 0.118, 0.555], [0.36, 0.36], color=C["ink2"], lw=0.6, zorder=1)
    box(ax, 0.48, 0.36, 0.15, 0.08, f"Not matched (hardware)\nmissing age: {m['dropped_missing_age']}\n"
        f"no eligible control: {m['dropped_no_match']}", fill="#F2F2F2")
    for dx in (-0.118, 0.118):
        arrow(ax, xr + dx, 0.41, xr + dx, 0.315)
    box(ax, xr, 0.26, 0.42, 0.11,
        f"Matched cohort (primary): {m['matched_sets']} hardware vs {2 * m['matched_sets']} controls\n"
        "1:2 exact on sex, manufacturer, field strength; age ± 5 years\n"
        f"Whole cohort (secondary): {n_def} vs {n_no}")
    arrow(ax, xr, 0.205, xr, 0.155)
    box(ax, xr, 0.105, 0.42, 0.10,
        "T2 radiomics within cord mask\nResNet-18: whole image, hardware levels masked,\ncord only, mask only")

    ps.OUT = OUT
    ps.save(fig, "fig_mri_flow")


if __name__ == "__main__":
    main()
