"""Figure for the external hardware check on Duke CSpineSeg (amendment 6; style: docs/figure_spec.md).

Output: results/mri_cspineseg/fig_cspineseg_hardware.{pdf,png}
(a) acquisition and demographics by hardware status, whole cohort and matched cohort, with the metadata-only AUROC;
(b) subject-level AUROC (95% CI) for hardware vs no hardware: radiomics and convolutional-network conditions,
    matched cohort (primary, filled) and whole cohort (open); prespecified thresholds drawn as reference lines.
All numbers are read from results/mri_cspineseg/analysis_c.json and analysis_ab.json.
"""
from pathlib import Path
import json, sys

sys.path.insert(0, str(Path(__file__).parent))
import paper_style as ps
from paper_style import C, DOUBLE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "mri_cspineseg"
HW, NOHW = C["ink2"], C["registry"]
RAD, NET = "#009E73", "#0072B2"


def panel_acq(ax, c):
    rows = [("field_3T", "3 T scanner"), ("siemens", "Siemens"), ("male", "Male")]
    cohorts = [("whole_cohort", "Whole cohort"), ("matched", "Matched")]
    y = 0
    yt, yl = [], []
    for key, name in cohorts:
        u = c["whole_cohort"]["univariable"] if key == "whole_cohort" else c["matched_cohort_univariable"]
        for var, lab in rows:
            for dy, share, col in [(-0.17, u[var]["share_hardware"], HW), (0.17, u[var]["share_no_hardware"], NOHW)]:
                ax.barh(y + dy, share * 100, height=0.32, color=col, edgecolor="none")
                ax.text(share * 100 + 1.5, y + dy, f"{share * 100:.0f}", va="center", fontsize=ps.FS_ANN)
            yt.append(y)
            yl.append(lab)
            y += 1
        ma = c["metadata_only_model"]["whole" if key == "whole_cohort" else "matched"]
        txt = f"{name}\nmetadata-only AUROC {ma['auroc']:.2f}"
        a8 = OUT / "amendment8_partA.json"
        if key == "matched" and a8.exists():
            sg = json.loads(a8.read_text())["metadata"]["set_grouped"]["pooled_auroc"]
            txt += f"\n({sg:.2f} with matched sets in one fold)"
        ax.text(98, y - (3.85 if "\n(" in txt else 3.6), txt, ha="right", va="center", fontsize=ps.FS_ANN, color=C["ink2"])
        y += 0.6
    ax.set_yticks(yt, yl)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Patients (%)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=HW, label="Hardware"), Patch(color=NOHW, label="No hardware")],
              loc="lower right", frameon=False, handlelength=1.0)
    ps.vgrid(ax)


def panel_auc(ax, ab):
    items = [("a_radiomics", "rad_all", "All\nfeatures", RAD), ("a_radiomics", "rad_shape", "Shape\nonly", RAD),
             ("a_radiomics", "rad_nohw", "Hardware\nlevels\nremoved", RAD),
             ("b_network", "whole_image", "Whole\nimage", NET), ("b_network", "whole_hwmasked_const", "Hardware\nlevels\nmasked", NET),
             ("b_network", "cord_only_const", "Cord\nonly", NET), ("b_network", "mask_only", "Mask\nonly", NET)]
    xs = [0, 1, 2, 3.6, 4.6, 5.6, 6.6]
    for x, (blk, cond, _, col) in zip(xs, items):
        for dx, cohort, filled in [(-0.14, "matched", True), (0.14, "whole", False)]:
            v = ab[blk][cohort]["discrimination"][cond]
            ps.ci(ax, x + dx, *v["ci95"], color=col)
            ax.plot(x + dx, v["auroc"], "o", color=col, mfc=col if filled else "white", mec=col, ms=ps.MS, zorder=3)
    ax.axhline(0.5, color=C["ink2"], lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.axhline(0.75, color=C["tag"], lw=0.6, ls=(0, (1, 1.5)), zorder=0)
    ax.plot([3.3, 3.9], [0.90, 0.90], color=C["tag"], lw=0.6, ls=(0, (1, 1.5)))
    ax.axvline(2.8, color=C["grid"], lw=0.6)
    ax.set_xticks(xs, [i[2] for i in items], fontsize=6.5)
    ax.set_xlim(-0.5, 7.1)
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("Subject-level AUROC (95% CI)")
    ax.text(1, 0.985, "Radiomics, T2 cord features", ha="center", va="top", fontsize=ps.FS, color=RAD)
    ax.text(5.1, 0.985, "Convolutional network", ha="center", va="top", fontsize=ps.FS, color=NET)
    ax.plot([], [], "o", color=C["ink2"], ms=ps.MS, label="Matched cohort (primary)")
    ax.plot([], [], "o", mfc="white", mec=C["ink2"], ms=ps.MS, label="Whole cohort")
    ax.plot([], [], color=C["tag"], lw=0.6, ls=(0, (1, 1.5)), label="Prespecified threshold\n(0.75; positive control 0.90)")
    leg = ax.legend(loc="lower left", frameon=True, handletextpad=0.3, facecolor="white", edgecolor="none", framealpha=1)
    leg.set_zorder(5)
    ps.hgrid(ax)


def main():
    c = json.loads((OUT / "analysis_c.json").read_text())
    ab = json.loads((OUT / "analysis_ab.json").read_text())
    fig = ps.figure(DOUBLE, 78)
    gs = fig.add_gridspec(1, 2, width_ratios=[0.75, 1.45])
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    panel_acq(ax_a, c)
    panel_auc(ax_b, ab)
    ps.letter(fig, ax_a, "a")
    ps.letter(fig, ax_b, "b")
    ps.OUT = OUT
    ps.save(fig, "fig_cspineseg_hardware")


if __name__ == "__main__":
    main()
