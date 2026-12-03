"""Step 8 - predict a flood 3 DAYS ahead.

Target: flood_stage_in_3_days = 1 if the mean river level on day t+3 is >= 42 ft.
Features: only values known on day t (same past-only features as before).

Same rules as the 1-day project:
  * chronological split: train = target day before 2021-01-01, test = issue day from 2021-01-01
    (the 3 issue days whose target falls in 2021 are removed)
  * cleaning statistics (medians) learned on train only; tomorrow's values are never features
  * everything is chosen with TimeSeriesSplit cross-validation on TRAIN (gap = 3 days);
    the test years are used once, at the end
Candidates: 3 rules, and 4 ML models x 3 feature sets (4, 5 and 16 features).
Choice: the highest train-CV F1 among ML models with train-CV recall >= 0.90; within 0.01 F1,
fewer features and the simpler model win. Each model's threshold = best F1 with recall >= 0.90
on out-of-fold train predictions.

Outputs: data/horizon3/{train,test}.csv, models/flood_model_3day_exploration.joblib (+ metadata),
         reports/horizon3/*.csv, reports/horizon3_report.md, reports/figures/horizon3_{metrics,confusion_matrices}.png
Run:  PYTHONPATH=src .venv/bin/python -m flood_prediction.horizon3
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from flood_prediction.cleaning import apply_cleaning, fit_cleaning, quality_flags
from flood_prediction.config import (DATA, FEATURES, FIGURES_DIR, FINAL_FEATURES, FLOOD_STAGE_FT, MODELS_DIR,
                                     PROCESSED_DIR, REPORTS_DIR, SEED, TEST_START)
from flood_prediction.data import make_features
from flood_prediction.plots import metrics_bars

HORIZON = 3
TARGET3 = "flood_stage_in_3_days"
OUT_DATA, OUT_REP = DATA / "horizon3", REPORTS_DIR / "horizon3"
MIN_RECALL, TIE = 0.90, 0.01
THRESHOLDS = np.round(np.arange(0.02, 0.99, 0.02), 2)
FEATURE_SETS = {
    "4 features": FINAL_FEATURES,
    "5 features": FINAL_FEATURES[:2] + ["stage_lag_7d"] + FINAL_FEATURES[2:],
    "16 features": FEATURES,
}


def scores(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, p), "recall": recall_score(y, p, zero_division=0),
            "precision": precision_score(y, p, zero_division=0), "f1": f1_score(y, p, zero_division=0),
            "TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn)}


def build_dataset():
    """Rows issued on day t with past-only features and the label of day t+3."""
    daily = pd.read_csv(PROCESSED_DIR / "daily_observations.csv", parse_dates=["date"]).set_index("date")
    daily = daily.asfreq("D")
    feats = make_features(daily)
    stage_t3 = daily["stage_ft"].shift(-HORIZON)
    df = feats[FEATURES + ["flood_stage_today"]].copy()
    df["target_date"] = df.index + pd.Timedelta(days=HORIZON)
    df[TARGET3] = (stage_t3 >= FLOOD_STAGE_FT).astype(float)
    df.loc[stage_t3.isna(), TARGET3] = np.nan                 # unknown future -> no label
    df = df.dropna(subset=["stage_ft", "stage_lag_1d", TARGET3]).reset_index()
    df[TARGET3] = df[TARGET3].astype(int)
    test_start = pd.Timestamp(TEST_START)
    train = df[df.target_date < test_start].copy()            # label must be in the past
    test = df[df.date >= test_start].copy()
    purged = len(df) - len(train) - len(test)
    medians = fit_cleaning(train)                             # TRAIN only
    parts = {}
    for name, d in [("train", train), ("test", test)]:
        d = apply_cleaning(d, medians).drop(columns=["target_date"])
        d["quality_flag"] = quality_flags(d["date"]).values
        parts[name] = d.reset_index(drop=True)
    assert parts["train"].date.max() < parts["test"].date.min()
    return parts["train"], parts["test"], purged


def rule_predict(X, kind):
    if kind == "persistence":                                 # flooded today -> flooded in 3 days
        return (X["stage_ft"] >= FLOOD_STAGE_FT).astype(int).to_numpy()
    return ((X["stage_ft"] + HORIZON * X["stage_change_1d"]) >= FLOOD_STAGE_FT).astype(int).to_numpy()


def scaled(m):
    return Pipeline([("scale", StandardScaler()), ("model", m)])


MODELS = [  # name, complexity, estimator, grid
    ("Logistic Regression", 1, scaled(LogisticRegression(max_iter=5000, class_weight="balanced", random_state=SEED)),
     {"model__C": [0.01, 0.1, 1, 10, 100]}),
    ("Decision Tree", 2, DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
     {"max_depth": [3, 4, 6], "min_samples_leaf": [5, 20, 50]}),
    ("Random Forest", 3, RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=SEED),
     {"max_depth": [4, 8, None], "min_samples_leaf": [5, 20]}),
    ("Gradient Boosting", 4, HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
     {"max_depth": [2, 3], "learning_rate": [0.03, 0.1], "max_iter": [100, 300]}),
]


def draw_cm(ax, r, title):
    ink, muted = "#0b0b0b", "#52514e"
    seq = LinearSegmentedColormap.from_list("seq", ["#f0efec", "#9ec5f4", "#2a78d6", "#104281"])
    cm = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]]).astype(int)
    ax.imshow(np.log1p(cm), cmap=seq, vmin=0, vmax=np.log1p(cm.sum()))
    lab = [["TN", "FP\nfalse alarm"], ["FN\nmissed flood", "TP\ncaught flood"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{lab[i][j]}", ha="center", va="center", fontsize=10,
                    color="#ffffff" if np.log1p(cm[i, j]) > np.log1p(cm.sum()) * 0.6 else ink)
    ax.set_xticks([0, 1], ["No flood", "Flood"]); ax.set_yticks([0, 1], ["No flood", "Flood"])
    ax.set_xlabel("Predicted (in 3 days)", color=muted); ax.set_ylabel("Actual (in 3 days)", color=muted)
    ax.set_title(f"{title}\nrecall {r['recall']:.2f} · precision {r['precision']:.2f} · F1 {r['f1']:.2f}",
                 loc="left", fontsize=9.5, color=ink)
    for s in ax.spines.values(): s.set_visible(False)


def main():
    for d in (OUT_DATA, OUT_REP, FIGURES_DIR, MODELS_DIR): d.mkdir(parents=True, exist_ok=True)
    train, test, purged = build_dataset()
    train.to_csv(OUT_DATA / "train.csv", index=False); test.to_csv(OUT_DATA / "test.csv", index=False)
    y_tr, y_te = train[TARGET3], test[TARGET3]
    print(f"3-day target | train {len(train)} rows ({y_tr.sum()} flood) | test {len(test)} rows ({y_te.sum()} flood) | purged {purged}")
    cv = TimeSeriesSplit(n_splits=4, gap=HORIZON)

    rows, fitted, info = [], {}, {}
    # rules (no training)
    for name, kind in [("Persistence rule", "persistence"), ("Trend rule (level + 3 x change)", "trend")]:
        ys, ps = [], []
        for a, b in cv.split(train):
            ys.append(y_tr.iloc[b].to_numpy()); ps.append(rule_predict(train.iloc[b], kind))
        rows.append({"model": name, "features": "rule", "complexity": 0, "threshold": None,
                     **scores(np.concatenate(ys), np.concatenate(ps))})
        info[name] = {"kind": kind}
    # ML models x feature sets
    for set_name, feats in FEATURE_SETS.items():
        for name, rank, est, grid in MODELS:
            key = f"{name} | {set_name}"
            search = GridSearchCV(est, grid, scoring="average_precision", cv=cv, n_jobs=-1).fit(train[feats], y_tr)
            ys, probs = [], []
            for a, b in cv.split(train):
                m = clone(search.best_estimator_).fit(train[feats].iloc[a], y_tr.iloc[a])
                ys.append(y_tr.iloc[b].to_numpy()); probs.append(m.predict_proba(train[feats].iloc[b])[:, 1])
            yo, po = np.concatenate(ys), np.concatenate(probs)
            curve = pd.DataFrame([{"threshold": t, **scores(yo, (po >= t).astype(int))} for t in THRESHOLDS])
            ok = curve[curve.recall >= MIN_RECALL]
            best = (ok if len(ok) else curve).sort_values(["f1", "threshold"], ascending=[False, False]).iloc[0]
            thr = float(best.threshold)
            rows.append({"model": key, "features": set_name, "complexity": rank, "threshold": thr,
                         **scores(yo, (po >= thr).astype(int))})
            fitted[key] = search.best_estimator_.fit(train[feats], y_tr)
            info[key] = {"features": feats, "threshold": thr,
                         "params": {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
                                    for k, v in search.best_params_.items()}}
            print(f"{key:40s} CV F1={rows[-1]['f1']:.3f} recall={rows[-1]['recall']:.3f} thr={thr}")
    cv_table = pd.DataFrame(rows).set_index("model")
    cv_table.round(4).to_csv(OUT_REP / "cv_train_comparison.csv")

    # choice (train CV only)
    ml = cv_table[cv_table.features != "rule"]
    eligible = ml[ml.recall >= MIN_RECALL] if (ml.recall >= MIN_RECALL).any() else ml
    near = eligible[eligible.f1 >= eligible.f1.max() - TIE].copy()
    near["n_features"] = near.features.str.split().str[0].astype(int)
    chosen = near.sort_values(["n_features", "complexity", "f1"], ascending=[True, True, False]).index[0]

    def predict(key, d):
        if key in fitted:
            return (fitted[key].predict_proba(d[info[key]["features"]])[:, 1] >= info[key]["threshold"]).astype(int)
        return rule_predict(d, info[key]["kind"])

    order = list(cv_table.index)
    train_table = pd.DataFrame([{"model": k, **scores(y_tr, predict(k, train))} for k in order]).set_index("model")
    test_table = pd.DataFrame([{"model": k, **scores(y_te, predict(k, test))} for k in order]).set_index("model")
    train_table.round(4).to_csv(OUT_REP / "train_comparison.csv"); test_table.round(4).to_csv(OUT_REP / "test_comparison.csv")

    # save chosen model
    joblib.dump(fitted[chosen], MODELS_DIR / "flood_model_3day_exploration.joblib")
    meta = {"model": chosen, "horizon_days": HORIZON, "target": TARGET3, "features": info[chosen]["features"],
            "decision_threshold": info[chosen]["threshold"], "settings": info[chosen]["params"],
            "selection_rule": f"max train-CV F1 among ML models with recall >= {MIN_RECALL}; within {TIE} F1 "
                              "fewer features, then simpler model",
            "cv_train": cv_table.loc[chosen, ["recall", "precision", "f1", "FN", "FP"]].to_dict(),
            "train": train_table.loc[chosen].to_dict(), "test": test_table.loc[chosen].to_dict()}
    (MODELS_DIR / "flood_model_3day_exploration_metadata.json").write_text(json.dumps(meta, indent=2, default=float))

    # figures: chosen model train/test + both rules on test
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    draw_cm(axes[0, 0], train_table.loc[chosen], f"{chosen} - TRAIN")
    draw_cm(axes[0, 1], test_table.loc[chosen], f"{chosen} - TEST")
    draw_cm(axes[1, 0], test_table.loc["Persistence rule"], "Persistence rule - TEST")
    draw_cm(axes[1, 1], test_table.loc["Trend rule (level + 3 x change)"], "Trend rule (level + 3 x change) - TEST")
    fig.suptitle("Flood in 3 days: chosen model (top) vs simple rules (bottom)", x=0.01, ha="left", fontsize=12)
    plt.tight_layout(); fig.savefig(FIGURES_DIR / "horizon3_confusion_matrices.png", dpi=150); plt.close(fig)

    metrics_bars([("Train cross-validation (used to choose)", cv_table), ("Test 2021–2025", test_table)],
                 FIGURES_DIR / "horizon3_metrics.png",
                 f"Flood in 3 days - exploration of {len(cv_table)} candidates: accuracy, precision, recall and F1",
                 chosen=chosen, rotate=35, per_model=1.5)
    (FIGURES_DIR / "horizon3_cv_f1.png").unlink(missing_ok=True)             # replaced by the chart above

    cols = ["accuracy", "recall", "precision", "f1", "TP", "FN", "FP", "TN"]
    try:
        tables = (cv_table[cols].round(3).to_markdown(), test_table[cols].round(3).to_markdown())
    except ImportError:
        tables = ("```\n" + cv_table[cols].round(3).to_string() + "\n```", "```\n" + test_table[cols].round(3).to_string() + "\n```")
    (REPORTS_DIR / "horizon3_report.md").write_text(
        f"# Flood in 3 days: model report\n\nTarget: mean river level on day t+3 >= 42 ft. Train {len(train)} rows "
        f"({int(y_tr.sum())} flood), test {len(test)} rows ({int(y_te.sum())} flood).\n\n"
        f"**Chosen model:** {chosen}, threshold {info[chosen]['threshold']}, settings {info[chosen]['params']}.\n\n"
        f"## Train cross-validation (used for the choice)\n{tables[0]}\n\n## Test 2021-2025 (used once)\n{tables[1]}\n\n"
        "![metrics](figures/horizon3_metrics.png)\n\n![confusion matrices](figures/horizon3_confusion_matrices.png)\n")

    pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)
    print(f"\nCHOSEN: {chosen} (threshold {info[chosen]['threshold']}, {info[chosen]['params']})")
    print("\nTRAIN CV:"); print(cv_table[["threshold"] + cols].round(3))
    print("\nTEST:"); print(test_table[cols].round(3))
    print("\nTRAIN (chosen):", train_table.loc[chosen][cols].round(3).to_dict())
    return {"chosen": chosen, "cv": cv_table, "train": train_table, "test": test_table, "info": info[chosen]}


if __name__ == "__main__":
    main()
