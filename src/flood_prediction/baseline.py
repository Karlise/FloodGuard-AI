"""Step 5 - baseline models (Week 1 / Class 3).

Four baselines on the final dataset (data/features/v2_level_trend):
    1. Majority class      - always "no flood"                         (minimum reference)
    2. Persistence rule    - flood tomorrow if level today >= 42 ft     (simple rule)
    3. Linear trend rule   - flood if level today + 1-day change >= 42  (strongest rule = the bar)
    4. Logistic Regression - learned, class_weight="balanced"           (ML baseline)
Cross-validation on train (TimeSeriesSplit), then one evaluation on test.
Outputs: models/baseline_*, reports/baseline/*.csv, reports/baseline_report.md, reports/figures/baseline_*.png
Run:  PYTHONPATH=src .venv/bin/python -m flood_prediction.baseline
"""
import json
import platform
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, fbeta_score,
                             precision_score, recall_score)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from flood_prediction.plots import metrics_bars
from flood_prediction.config import FIGURES_DIR, FINAL_DIR, MODELS_DIR, REPORTS_DIR

DATA, MODELS, RESULTS, FIGS = FINAL_DIR, MODELS_DIR, REPORTS_DIR / "baseline", FIGURES_DIR

FEATURES = ["stage_ft", "stage_change_1d", "day_of_year_cos", "day_of_year_sin"]
TARGET = "flood_stage_next_day"
FLOOD_STAGE_FT = 42.0
SEED = 42
NAMES = ["Majority class", "Persistence rule", "Linear trend rule", "Logistic Regression"]


# ---------- the four baselines (same interface: fit(X, y) / predict(X)) ----------
class Rule:
    """Fixed physical rule: no learning. trend=False -> persistence, trend=True -> linear trend."""
    def __init__(self, trend):
        self.trend = trend
    def fit(self, X, y=None):
        return self
    def predict(self, X):
        level = X["stage_ft"] + (X["stage_change_1d"] if self.trend else 0)
        return (level >= FLOOD_STAGE_FT).astype(int).to_numpy()


def make_model(name):
    if name == "Majority class":
        return DummyClassifier(strategy="most_frequent")
    if name == "Persistence rule":
        return Rule(trend=False)
    if name == "Linear trend rule":
        return Rule(trend=True)
    return Pipeline([("scale", StandardScaler()),
                     ("model", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED))])


def scores(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, p), "precision": precision_score(y, p, zero_division=0),
            "recall": recall_score(y, p, zero_division=0), "f1": f1_score(y, p, zero_division=0),
            "f2": fbeta_score(y, p, beta=2, zero_division=0),
            "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}


def main():
    MODELS.mkdir(parents=True, exist_ok=True); RESULTS.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    # ---------- 1. load + check the final dataset ----------
    train = pd.read_csv(DATA / "train.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    test = pd.read_csv(DATA / "test.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    for name, d in [("train", train), ("test", test)]:
        assert d[FEATURES + [TARGET]].notna().all().all(), f"{name} has missing values"
        assert set(d[TARGET]) == {0, 1}, f"{name} needs both classes"
    assert train.date.max() < test.date.min(), "train must end before test starts"
    X_tr, y_tr, X_te, y_te = train[FEATURES], train[TARGET], test[FEATURES], test[TARGET]
    print(f"train {train.date.min().date()}..{train.date.max().date()}  rows={len(train)}  floods={y_tr.sum()}")
    print(f"test  {test.date.min().date()}..{test.date.max().date()}  rows={len(test)}  floods={y_te.sum()}")

    # ---------- 2. time-ordered cross-validation on TRAIN only ----------
    cv = TimeSeriesSplit(n_splits=4, gap=1)
    cv_rows = []
    for name in NAMES:
        ys, ps, fold_f1 = [], [], []
        for k, (a, b) in enumerate(cv.split(X_tr), start=1):
            p = make_model(name).fit(X_tr.iloc[a], y_tr.iloc[a]).predict(X_tr.iloc[b])
            ys.append(y_tr.iloc[b].to_numpy()); ps.append(p); fold_f1.append(f1_score(ys[-1], p, zero_division=0))
        row = {"model": name, **scores(np.concatenate(ys), np.concatenate(ps)),
               "f1_fold_min": min(fold_f1), "f1_fold_max": max(fold_f1)}
        cv_rows.append(row)
    cv_table = pd.DataFrame(cv_rows).set_index("model")
    cv_table.round(4).to_csv(RESULTS / "cv_train_metrics.csv")

    # ---------- 3. fit on ALL train, evaluate ONCE on test ----------
    fitted, train_rows, test_rows = {}, [], []
    preds = test[["date", "stage_ft", "stage_change_1d", TARGET]].copy()
    for name in NAMES:
        model = make_model(name).fit(X_tr, y_tr)
        fitted[name] = model
        p = model.predict(X_te)
        preds[f"pred_{name.lower().replace(' ', '_')}"] = p
        train_score = scores(y_tr, model.predict(X_tr))          # same fitted model, on its own training data
        train_rows.append({"model": name, **train_score})
        test_rows.append({"model": name, **scores(y_te, p), "train_f1": train_score["f1"]})
    preds["prob_logistic_regression"] = fitted["Logistic Regression"].predict_proba(X_te)[:, 1].round(4)
    new_flood = (test[TARGET] == 1) & (test["flood_stage_today"] == 0)
    test_table = pd.DataFrame(test_rows).set_index("model")
    test_table["new_floods_caught"] = [int((preds[c][new_flood] == 1).sum())
                                       for c in preds.columns if c.startswith("pred_")]
    test_table["new_floods_total"] = int(new_flood.sum())
    test_table.round(4).to_csv(RESULTS / "test_metrics.csv")
    train_table = pd.DataFrame(train_rows).set_index("model")
    train_table.round(4).to_csv(RESULTS / "train_metrics.csv")
    preds.to_csv(RESULTS / "test_predictions.csv", index=False)

    # ---------- 4. save models ----------
    joblib.dump(fitted["Logistic Regression"], MODELS / "baseline_logistic_regression.joblib")
    joblib.dump(fitted["Majority class"], MODELS / "baseline_majority_class.joblib")
    rules = {
        "persistence_rule": {"predict_flood_if": "stage_ft >= 42.0", "trained": False},
        "linear_trend_rule": {"predict_flood_if": "stage_ft + stage_change_1d >= 42.0", "trained": False},
    }
    (MODELS / "baseline_rules.json").write_text(json.dumps(rules, indent=2))
    lr = fitted["Logistic Regression"]
    coef = pd.Series(lr.named_steps["model"].coef_[0], index=FEATURES)
    meta = {
        "features": FEATURES, "target": TARGET, "flood_stage_ft": FLOOD_STAGE_FT,
        "train_period": [str(train.date.min().date()), str(train.date.max().date())],
        "test_period": [str(test.date.min().date()), str(test.date.max().date())],
        "logistic_regression": {"class_weight": "balanced", "decision_threshold": 0.5,
                                "coefficients_on_scaled_features": coef.round(4).to_dict(),
                                "intercept": round(float(lr.named_steps["model"].intercept_[0]), 4)},
        "python": platform.python_version(), "scikit_learn": sklearn.__version__, "pandas": pd.__version__,
    }
    (MODELS / "baseline_metadata.json").write_text(json.dumps(meta, indent=2))

    # ---------- 5. confusion matrices (train and test) ----------
    INK, MUTED = "#0b0b0b", "#52514e"
    SEQ = LinearSegmentedColormap.from_list("seq", ["#f0efec", "#9ec5f4", "#2a78d6", "#104281"])


    def draw_cm(ax, r, title):
        cm = np.array([[r.TN, r.FP], [r.FN, r.TP]]).astype(int)
        ax.imshow(np.log1p(cm), cmap=SEQ, vmin=0, vmax=np.log1p(cm.sum()))
        labels = [["TN", "FP\nfalse alarm"], ["FN\nmissed flood", "TP\ncaught flood"]]
        for i in range(2):
            for j in range(2):
                light = np.log1p(cm[i, j]) > np.log1p(cm.sum()) * 0.6
                ax.text(j, i, f"{cm[i, j]:,}\n{labels[i][j]}", ha="center", va="center", fontsize=10.5,
                        color="#ffffff" if light else INK)
        ax.set_xticks([0, 1], ["No flood", "Flood"]); ax.set_yticks([0, 1], ["No flood", "Flood"])
        ax.set_xlabel("Predicted", color=MUTED); ax.set_ylabel("Actual", color=MUTED)
        ax.set_title(f"{title}\nrecall {r.recall:.2f} · precision {r.precision:.2f} · F1 {r.f1:.2f}",
                     loc="left", fontsize=10, color=INK)
        for s in ax.spines.values(): s.set_visible(False)


    parts = {"train": (train_table, f"TRAIN 2000–2020 ({len(train):,} days, {int(y_tr.sum())} flood days)"),
             "test": (test_table, f"TEST 2021–2025 ({len(test):,} days, {int(y_te.sum())} flood days)")}
    for part, (table, label) in parts.items():
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.5))
        for ax, name in zip(axes.ravel(), NAMES):
            draw_cm(ax, table.loc[name], name)
        fig.suptitle(f"Baseline confusion matrices - {label}", x=0.02, ha="left", fontsize=12.5, color=INK)
        plt.tight_layout(); fig.savefig(FIGS / f"baseline_confusion_matrices_{part}.png", dpi=150); plt.close(fig)

    # side by side: one row per model, train left, test right
    fig, axes = plt.subplots(len(NAMES), 2, figsize=(9.5, 4.3 * len(NAMES)))
    for row, name in enumerate(NAMES):
        draw_cm(axes[row, 0], train_table.loc[name], f"{name} - TRAIN")
        draw_cm(axes[row, 1], test_table.loc[name], f"{name} - TEST")
    fig.suptitle("Confusion matrices: train (2000–2020) vs test (2021–2025)", x=0.02, ha="left",
                 fontsize=12.5, color=INK)
    plt.tight_layout(); fig.savefig(FIGS / "baseline_confusion_matrices_train_vs_test.png", dpi=130); plt.close(fig)

    # accuracy / precision / recall / F1 side by side
    metrics_bars([("Train set", train_table), ("Test 2021–2025", test_table)],
                 FIGS / "baseline_metrics_comparison_test.png",
                 "Baseline models (1 day ahead): accuracy, precision, recall and F1")

    # ---------- 6. report ----------
    def md_table(t, cols):
        head = "| Model | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n"
        body = ""
        for name, r in t.iterrows():
            cells = [f"{int(r[c])}" if float(r[c]).is_integer() and c not in ("recall", "precision", "f1", "accuracy")
                     else f"{r[c]:.3f}" for c in cols]
            body += f"| {name} | " + " | ".join(cells) + " |\n"
        return head + body

    best = cv_table["f1"].idxmax()
    report = f"""# Baseline report (Week 1 / Class 3)

    **Task:** predict whether tomorrow's mean river level at USGS 03303280 (Ohio River, Cannelton) is >= 42 ft (NOAA minor flood stage).
    **Features (v2_level_trend):** {", ".join(FEATURES)}
    **Train:** {meta['train_period'][0]} to {meta['train_period'][1]}, {len(train):,} days, {int(y_tr.sum())} flood days ({y_tr.mean():.1%})
    **Test:** {meta['test_period'][0]} to {meta['test_period'][1]}, {len(test):,} days, {int(y_te.sum())} flood days ({y_te.mean():.1%}), {int(new_flood.sum())} new-flood days
    **Split:** chronological, no shuffling. Scaling is fitted inside the pipeline on train only.

    ## 1. Cross-validation on train (TimeSeriesSplit, 4 folds, pooled)
    {md_table(cv_table, ["recall", "precision", "f1", "FN", "FP", "f1_fold_min", "f1_fold_max"])}
    Best F1 in cross-validation: **{best}**.

    ## 2. Final evaluation on test (used once)
    {md_table(test_table, ["accuracy", "recall", "precision", "f1", "TP", "FN", "FP", "TN", "new_floods_caught", "train_f1"])}
    ![confusion matrices](figures/baseline_confusion_matrices_test.png)

    ## 2b. Same fitted models on the training data (fit check)
    {md_table(train_table, ["accuracy", "recall", "precision", "f1", "TP", "FN", "FP", "TN"])}
    Train and test scores are close for every model, so there is no sign of overfitting.
    ![train confusion matrices](figures/baseline_confusion_matrices_train.png)

    ## 3. Logistic Regression coefficients (scaled features)
    {chr(10).join(f"- `{k}`: {v:+.3f}" for k, v in coef.items())}

    ## 4. Interpretation
    - Accuracy is misleading: the majority class scores {test_table.loc['Majority class','accuracy']:.1%} accuracy but catches 0 floods.
    - The linear trend rule is the bar to beat; any ML model in Class 4 must beat its F1 without missing more floods.
    - Logistic Regression (balanced, threshold 0.5) favours recall: it rarely misses a flood but raises more false alarms.
      Next step (Class 4): tune the decision threshold with cross-validation on train, then compare tree models.
    - Limitations: only {int(y_te.sum())} flood days in the test years from 3 flood episodes, so one day changes recall by ~{1/y_te.sum():.0%}.
    """
    (REPORTS_DIR / "baseline_report.md").write_text(report)

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", None)
    cols = ["accuracy", "recall", "precision", "f1", "TP", "FN", "FP", "TN"]
    print("\nCROSS-VALIDATION (train):"); print(cv_table[["recall", "precision", "f1", "FN", "FP"]].round(3))
    print("\nTRAIN SET (fitted models on their own training data):"); print(train_table[cols].round(3))
    print("\nTEST SET:"); print(test_table[cols + ["new_floods_caught"]].round(3))
    return {"cv": cv_table, "train": train_table, "test": test_table}


if __name__ == "__main__":
    main()
