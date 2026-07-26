import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import PLOTS_DIR, SYSTEM_TARGETS, TARGETS


TARGET_LABELS = {"a": "a (Å)", "b": "b (Å)", "c": "c (Å)"}
KEPT_FIELDS = list(TARGET_LABELS.keys())


def plot_predictions(system_name, model, X_test, y_test, r2_score):
    orig_targets = SYSTEM_TARGETS.get(system_name, TARGETS)
    kept = [i for i, t in enumerate(orig_targets) if t in KEPT_FIELDS]
    targets = [orig_targets[i] for i in kept]
    n = len(targets)
    if n == 0:
        return

    y_pred = model.predict(X_test)

    if hasattr(y_test, "values"):
        y_test = y_test.values[:, kept] if y_test.ndim > 1 else y_test.values
    else:
        y_test = y_test[:, kept] if y_test.ndim > 1 else y_test
    y_pred = y_pred[:, kept] if y_pred.ndim > 1 else y_pred

    n_cols = min(n, 3)
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
    axes_f = axes.flatten() if n_rows > 1 else (axes if n > 1 else [axes])

    for i in range(n):
        ax = axes_f[i]
        tv = y_test[:, i]
        pv = y_pred[:, i]

        ax.scatter(tv, pv, alpha=0.3, s=8, c="#2196F3", edgecolors="none")

        lo = min(tv.min(), pv.min())
        hi = max(tv.max(), pv.max())
        if lo == hi:
            lo -= 1
            hi += 1
        ax.plot([lo, hi], [lo, hi], "r--", lw=1.5, alpha=0.7, label="y = x")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(f"True {TARGET_LABELS.get(targets[i], targets[i])}", fontsize=11)
        ax.set_ylabel(f"Predicted {TARGET_LABELS.get(targets[i], targets[i])}", fontsize=11)
        ax.set_title(f"{system_name.title()} - {targets[i]}", fontsize=12)
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(alpha=0.3)
        ax.set_aspect("equal")

        pt_r2 = np.corrcoef(tv, pv)[0, 1] ** 2 if tv.std() > 0 and pv.std() > 0 else 0
        ax.text(0.05, 0.95, f"R² = {pt_r2:.4f}",
                transform=ax.transAxes, fontsize=11, va="top",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    for j in range(i + 1, len(axes_f)):
        axes_f[j].axis("off")

    fig.suptitle(f"{system_name.title()} — Predicted vs True (Overall R² = {r2_score:.4f})", fontsize=14, y=1.02)
    fig.tight_layout()

    path = f"{PLOTS_DIR}/{system_name}_pred_vs_truth.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot saved: {path}")
