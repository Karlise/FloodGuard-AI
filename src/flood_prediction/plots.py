"""Shared chart: accuracy, precision, recall and F1 side by side for each model."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METRICS = ["accuracy", "precision", "recall", "f1"]
LABELS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1"}
COLORS = {"accuracy": "#2a78d6", "precision": "#eb6834", "recall": "#1baf7a", "f1": "#eda100"}  # fixed order
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"


def metrics_bars(panels, path, title, chosen=None, rotate=0, per_model=2.3):
    """panels: list of (panel title, DataFrame indexed by model with the 4 metric columns)."""
    models = list(panels[0][1].index)
    width = 0.19
    fig, axes = plt.subplots(len(panels), 1, figsize=(max(8, per_model * len(models)), 3.9 * len(panels)), squeeze=False)
    for ax, (panel_title, table) in zip(axes[:, 0], panels):
        x = np.arange(len(models))
        for k, m in enumerate(METRICS):
            vals = table.loc[models, m].astype(float).to_numpy()
            bars = ax.bar(x + (k - 1.5) * width, vals, width * 0.9, color=COLORS[m], label=LABELS[m],
                          edgecolor=SURFACE, linewidth=1)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom",
                        fontsize=7.5 if per_model >= 2 else 6, color=MUTED, rotation=0 if per_model >= 2 else 90)
        names = [f"{n}\n(chosen)" if n == chosen else n for n in models]
        ax.set_xticks(x, names, fontsize=9, color=INK, rotation=rotate, ha="right" if rotate else "center")
        for lab, n in zip(ax.get_xticklabels(), models):
            if n == chosen:
                lab.set_fontweight("bold")
        ax.set_ylim(0, 1.12); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_title(panel_title, loc="left", fontsize=10.5, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", colors=MUTED, labelsize=8.5)
    # title and legend each get their own row above the panels, so nothing overlaps
    top = 1 - 0.85 / fig.get_figheight()
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK, y=0.995)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, frameon=False, loc="upper left", fontsize=9,
               bbox_to_anchor=(0.005, 1 - 0.42 / fig.get_figheight()))
    plt.tight_layout(rect=(0, 0, 1, top)); fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
