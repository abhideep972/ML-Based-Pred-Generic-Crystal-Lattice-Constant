import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import PLOTS_DIR, CRYSTAL_SYSTEMS, TUNE_SYSTEMS, SEPARATE_SYSTEMS


def plot_cv_r2_comparison(all_summaries):
    summary_map = {s["system"]: s for s in all_summaries}
    names = [s[0].title() for s in CRYSTAL_SYSTEMS]
    cv_scores = [summary_map[s[0]]["cv_r2"] for s in CRYSTAL_SYSTEMS]
    cv_stds = [summary_map[s[0]]["cv_r2_std"] for s in CRYSTAL_SYSTEMS]

    colors = []
    for sys_name, _, _ in CRYSTAL_SYSTEMS:
        if sys_name in TUNE_SYSTEMS and sys_name in SEPARATE_SYSTEMS:
            colors.append("#E91E63")
        elif sys_name in TUNE_SYSTEMS:
            colors.append("#FF9800")
        elif sys_name in SEPARATE_SYSTEMS:
            colors.append("#9C27B0")
        else:
            colors.append("#4CAF50")

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, cv_scores, yerr=cv_stds, color=colors, alpha=0.85,
                  edgecolor="white", capsize=4, error_kw={"linewidth": 1.5})
    for bar, val in zip(bars, cv_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylabel("CV R²", fontsize=11)
    ax.set_ylim(0, 1.08)
    ax.tick_params(labelsize=9)
    ax.axhline(y=0.8, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#4CAF50", label="6-target shared, fast"),
        Patch(facecolor="#FF9800", label="6-target shared, tuned"),
        Patch(facecolor="#9C27B0", label="2-target separate"),
        Patch(facecolor="#E91E63", label="2-target separate + tuned"),
    ]
    ax.legend(handles=legend_elements, fontsize=8, loc="lower right")

    fig.suptitle("5-Fold CV R² by Crystal System", fontsize=13, y=1.02)
    fig.tight_layout()
    path = f"{PLOTS_DIR}/cv_r2_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot saved: {path}")
