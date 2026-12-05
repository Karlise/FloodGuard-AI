"""Step 4 - explore the cleaned data and engineer the feature set (Class 2 + Class 4).

Part A - exploration charts (train only): river level history, correlation matrix of all 18 cleaned features,
         outliers (IQR rule, kept), distribution of the 3-day label in train and test.
Part B - feature engineering rule (team decision): keep only features whose correlation with every other kept
         feature is |r| <= 0.7, measured on TRAIN. Greedy order: the river level and its 1-day change first
         (the flood label is defined on the level, and the change says if it is rising), then the rest by
         |r| with the target. Highly correlated features carry the same information twice, which makes a
         Logistic Regression unstable and hard to explain.

Input : data/clean/{train,test}_clean.csv
Output: data/features/{train,test}.csv (kept features + target), reports/feature_selection.json,
        reports/figures/{river_level_history,correlation_matrix,correlation_matrix_selected,outliers_boxplots,
                         dataset_distribution}.png
Run:  PYTHONPATH=src .venv/bin/python -m flood_prediction.features
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from flood_prediction.cleaning import CLEAN_DIR, INFO_COLUMNS, MISSING_FLAG, MODEL_FEATURES
from flood_prediction.config import (FEATURE_REPORT, FEATURES, FEATURES_DIR, FIGURES_DIR, FLOOD_STAGE_FT,
                                     PROCESSED_DIR, TARGET, TEST_START)

MAX_ABS_CORR = 0.7                      # keep a feature only if |r| <= 0.7 with every kept feature
FIRST = ["stage_ft", "stage_change_1d"]
BLUE, RED, ORANGE, INK, MUTED, GRID = "#2a78d6", "#d03b3b", "#eb6834", "#0b0b0b", "#52514e", "#e1e0d9"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#f0efec", "#ec835a", "#d03b3b"])


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ---------------- Part A: exploration charts ----------------
def plot_history():
    daily = pd.read_csv(PROCESSED_DIR / "daily_observations.csv", parse_dates=["date"]).set_index("date")
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.plot(daily.index, daily.stage_ft, color=BLUE, lw=0.6, label="Daily mean river level")
    ax.axhline(FLOOD_STAGE_FT, color=RED, ls="--", lw=1, label="Flood stage 42 ft")
    ax.axvline(pd.Timestamp(TEST_START), color=MUTED, lw=1)
    ax.text(pd.Timestamp("2021-03-01"), 49, "test years →", color=MUTED)
    ax.set_ylabel("ft"); ax.legend(frameon=False, loc="upper left"); style(ax)
    ax.set_title("Ohio River at Cannelton: daily river level 2000–2025", loc="left")
    plt.tight_layout(); fig.savefig(FIGURES_DIR / "river_level_history.png", dpi=150); plt.close(fig)


def plot_correlation(train, cols=None, name="correlation_matrix.png",
                     title="Correlation matrix: 18 cleaned features + 3-day target (train 2000–2020)"):
    cols = (cols or MODEL_FEATURES) + [TARGET]
    corr = train[cols].corr()
    small = len(cols) < 10
    fig, ax = plt.subplots(figsize=(7.5, 6.2) if small else (11, 9))
    im = ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right"); ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10 if small else 6, color="#ffffff" if abs(v) > .75 else INK)
    fig.colorbar(im, ax=ax, shrink=.7, label="Pearson r")
    ax.set_title(title, loc="left")
    plt.tight_layout(); fig.savefig(FIGURES_DIR / name, dpi=150); plt.close(fig)
    if small:
        return None
    pairs = corr.drop(index=TARGET, columns=TARGET)
    pairs = pairs.where(np.triu(np.ones(pairs.shape), 1).astype(bool)).stack()
    return {"pairs": int(len(pairs)), "pairs_abs_r_ge_0.95": int((pairs.abs() >= 0.95).sum()),
            "level_vs_flow_r": round(float(corr.loc["stage_ft", "discharge_cfs"]), 3),
            "abs_r_with_target": corr[TARGET].drop(TARGET).abs().sort_values(ascending=False).round(3).to_dict()}


def plot_outliers(train, test, show=("stage_ft", "stage_change_1d", "stage_lag_7d")):
    rows = []
    fig, axes = plt.subplots(1, len(show), figsize=(12, 4))
    for ax, c in zip(axes, show):
        q1, q3 = train[c].quantile([.25, .75]); iqr = q3 - q1; lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        for name, d in [("train", train), ("test", test)]:
            out = ~d[c].between(lo, hi)
            rows.append({"feature": c, "part": name, "fence_low": round(lo, 2), "fence_high": round(hi, 2),
                         "outliers": int(out.sum()), "of which flood in 3 days": int((out & (d[TARGET] == 1)).sum())})
        ax.boxplot([train[c], test[c]], tick_labels=["train", "test"], widths=.5, patch_artist=True,
                   flierprops=dict(marker="o", markersize=3, markerfacecolor=ORANGE, markeredgecolor=ORANGE, alpha=.6),
                   boxprops=dict(facecolor="#cde2fb", edgecolor=BLUE), medianprops=dict(color=INK),
                   whiskerprops=dict(color=BLUE), capprops=dict(color=BLUE))
        ax.set_title(c, loc="left"); style(ax)
    fig.suptitle("Outliers (orange, IQR rule) are kept: they are real high water, not sensor errors", x=.01, ha="left")
    plt.tight_layout(); fig.savefig(FIGURES_DIR / "outliers_boxplots.png", dpi=150); plt.close(fig)
    return rows


def plot_distribution(train, test):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    ax = axes[0]
    for k, (lab, col) in enumerate([("No flood in 3 days (0)", BLUE), ("Flood in 3 days (1)", RED)]):
        vals = [(train[TARGET] == k).sum(), (test[TARGET] == k).sum()]
        shares = [(train[TARGET] == k).mean(), (test[TARGET] == k).mean()]
        bars = ax.bar(np.arange(2) + (k - .5) * .36, vals, .34, color=col, label=lab)
        for b, v, sh in zip(bars, vals, shares):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n{sh:.1%}", ha="center", va="bottom", fontsize=8, color=MUTED)
    ax.set_xticks([0, 1], ["train 2000–2020", "test 2021–2025"]); ax.set_yscale("log"); ax.set_ylim(10, 60000)
    ax.set_title("Class balance (log scale): imbalanced in both", loc="left"); ax.legend(frameon=False, fontsize=8); style(ax)
    for ax, c in zip(axes[1:], ["stage_ft", "stage_change_1d"]):
        bins = np.histogram_bin_edges(train[c], 40)
        ax.hist(train.loc[train[TARGET] == 0, c], bins=bins, density=True, color=BLUE, alpha=.55, label="No flood in 3 days")
        ax.hist(train.loc[train[TARGET] == 1, c], bins=bins, density=True, color=RED, alpha=.65, label="Flood in 3 days")
        ax.set_title(c, loc="left"); ax.legend(frameon=False, fontsize=8); style(ax)
    fig.suptitle("After feature engineering: few flood days in train AND test; floods start from a high, rising river",
                 x=.01, ha="left")
    plt.tight_layout(); fig.savefig(FIGURES_DIR / "dataset_distribution.png", dpi=150); plt.close(fig)


# ---------------- Part B: feature engineering rule ----------------
def select_features(train, limit=MAX_ABS_CORR, first=FIRST):
    """Greedy: keep a feature only if |r| <= limit with every feature already kept. Returns (kept, dropped)."""
    cands = list(FEATURES)                               # history_incomplete is left out (see report)
    corr = train[cands].corr().abs()
    strength = train[cands].corrwith(train[TARGET]).abs().sort_values(ascending=False)
    order = list(first) + [f for f in strength.index if f not in first]
    kept, dropped = [], {}
    for f in order:
        blockers = [k for k in kept if corr.loc[f, k] > limit]
        if blockers:
            worst = max(blockers, key=lambda k: corr.loc[f, k])
            dropped[f] = {"too_similar_to": worst, "abs_r": round(float(corr.loc[f, worst]), 3)}
        else:
            kept.append(f)
    return [f for f in FEATURES if f in kept], dropped


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True); FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(CLEAN_DIR / "train_clean.csv", parse_dates=["date"])
    test = pd.read_csv(CLEAN_DIR / "test_clean.csv", parse_dates=["date"])

    plot_history()
    corr_info = plot_correlation(train)
    kept, dropped = select_features(train)
    plot_correlation(train, kept, "correlation_matrix_selected.png",
                     f"After feature engineering: the {len(kept)} kept features (|r| ≤ {MAX_ABS_CORR}) + target")
    outliers = plot_outliers(train, test)
    plot_distribution(train, test)

    for name, d in (("train", train), ("test", test)):
        d[INFO_COLUMNS + kept + [TARGET]].to_csv(FEATURES_DIR / f"{name}.csv", index=False, date_format="%Y-%m-%d")

    pair = train[kept].corr().abs().where(lambda m: m < 1)
    flood_rows = train[train[TARGET] == 1]
    report = {
        "rule": f"keep a feature only if |Pearson r| <= {MAX_ABS_CORR} with every kept feature (train only)",
        "order": f"{', '.join(FIRST)} first, then by |r| with the target",
        "chosen_features": kept, "dropped_features": dropped,
        "max_abs_r_between_kept": round(float(pair.max().max()), 3),
        "excluded": {MISSING_FLAG: f"it is 1 on {int(flood_rows[MISSING_FLAG].sum())} of {len(flood_rows)} train "
                                   "flood-in-3-days rows, so a model would learn the false rule 'patched data = safe'"},
        "flood_share": {"train": round(float(train[TARGET].mean()), 4), "test": round(float(test[TARGET].mean()), 4)},
        "correlation": corr_info, "outliers_iqr_kept": outliers,
        "rows": {"train": len(train), "test": len(test)},
    }
    FEATURE_REPORT.write_text(json.dumps(report, indent=2))
    print(f"kept {len(kept)} features (|r| <= {MAX_ABS_CORR}): {kept}")
    print(f"dropped {len(dropped)}: " + ", ".join(f"{f} (r={d['abs_r']} with {d['too_similar_to']})" for f, d in dropped.items()))
    return {"features": kept, "dropped": dropped, "report": report}


if __name__ == "__main__":
    main()
