"""Step 5 - baseline models for the 3-day warning (Week 1 / Class 3).

Four simple references, on the chosen features (data/features/):
    1. Majority class       always "no flood"                                   (minimum reference)
    2. Persistence rule     flood in 3 days if the river is >= 42 ft today      (no learning)
    3. Linear trend rule    flood in 3 days if level + 3 x (1-day change) >= 42 ft   (no learning)
    4. Logistic Regression  default settings (C = 1, threshold 0.5), class_weight="balanced"  (ML baseline)
Scored with time-ordered cross-validation on TRAIN, then once on train (fit check) and test.
Main metric: F2 (recall counts twice as much as precision).
Outputs: models/baseline_logistic_regression.joblib, reports/baseline/*.csv, reports/baseline_report.md,
         reports/figures/baseline_{metrics,confusion_matrices,logreg_confusion_matrix}.png
Run:  PYTHONPATH=src .venv/bin/python -m flood_prediction.baseline
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from flood_prediction.config import (FEATURE_REPORT, FEATURES_DIR, FIGURES_DIR, MODELS_DIR, REPORTS_DIR, SEED,
                                     TARGET)
from flood_prediction.evaluation import (COUNT_COLS, METRIC_COLS, cv_rule, cv_splitter, draw_cm,
                                         oof_probabilities, rule_predict, scores)
from flood_prediction.plots import metrics_bars

OUT = REPORTS_DIR / "baseline"
NAMES = ["Majority class", "Persistence rule", "Linear trend rule", "Logistic Regression"]
RULES = {"Persistence rule": "persistence", "Linear trend rule": "trend"}


def main():
    for d in (OUT, FIGURES_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    feats = json.loads(FEATURE_REPORT.read_text())["chosen_features"]
    train = pd.read_csv(FEATURES_DIR / "train.csv", parse_dates=["date"])
    test = pd.read_csv(FEATURES_DIR / "test.csv", parse_dates=["date"])
    X_tr, y_tr, X_te, y_te = train[feats], train[TARGET], test[feats], test[TARGET]

    lr = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(
        max_iter=5000, class_weight="balanced", random_state=SEED))])
    val = np.concatenate([b for _, b in cv_splitter().split(X_tr)])          # all CV validation rows
    cv = {"Majority class": scores(y_tr.iloc[val], np.zeros(len(val)))}
    for name, kind in RULES.items():
        cv[name] = cv_rule(X_tr, y_tr, kind)
    yo, po = oof_probabilities(lr, X_tr, y_tr)
    cv["Logistic Regression"] = scores(yo, po >= 0.5)
    lr.fit(X_tr, y_tr)
    joblib.dump(lr, MODELS_DIR / "baseline_logistic_regression.joblib")

    def predict(name, X):
        if name == "Majority class":
            return np.zeros(len(X), dtype=int)
        if name in RULES:
            return rule_predict(X, RULES[name])
        return (lr.predict_proba(X)[:, 1] >= 0.5).astype(int)

    tables = {"cv": pd.DataFrame(cv).T.loc[NAMES],
              "train": pd.DataFrame({n: scores(y_tr, predict(n, X_tr)) for n in NAMES}).T,
              "test": pd.DataFrame({n: scores(y_te, predict(n, X_te)) for n in NAMES}).T}
    for k, t in tables.items():
        t.rename_axis("model").round(4).to_csv(OUT / f"{k}_metrics.csv")

    # charts
    metrics_bars([("Train cross-validation", tables["cv"]), ("Test 2021–2025", tables["test"])],
                 FIGURES_DIR / "baseline_metrics.png",
                 "Baselines, flood in 3 days: accuracy, precision, recall, F1 and F2")
    fig, axes = plt.subplots(len(NAMES), 2, figsize=(10, 4.3 * len(NAMES)))
    for row, n in enumerate(NAMES):
        draw_cm(axes[row, 0], tables["train"].loc[n], f"{n} - TRAIN")
        draw_cm(axes[row, 1], tables["test"].loc[n], f"{n} - TEST")
    fig.suptitle("Baseline confusion matrices: train 2000–2020 (left) vs test 2021–2025 (right)", x=0.01, ha="left",
                 fontsize=12)
    plt.tight_layout(); fig.savefig(FIGURES_DIR / "baseline_confusion_matrices.png", dpi=130); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    draw_cm(axes[0], tables["train"].loc["Logistic Regression"], "TRAIN 2000–2020")
    draw_cm(axes[1], tables["test"].loc["Logistic Regression"], "TEST 2021–2025")
    fig.suptitle("Baseline model: Logistic Regression (default settings, threshold 0.5)", x=0.01, ha="left", fontsize=12)
    plt.tight_layout(); fig.savefig(FIGURES_DIR / "baseline_logreg_confusion_matrix.png", dpi=160); plt.close(fig)

    cols = METRIC_COLS + COUNT_COLS
    fmt = lambda t: "```\n" + t[cols].astype(float).round(3).to_string() + "\n```"
    best = tables["cv"]["f2"].astype(float).idxmax()
    (REPORTS_DIR / "baseline_report.md").write_text(
        "# Baselines: flood in 3 days (Class 3)\n\n"
        f"Task: will the mean river level at Cannelton be >= 42 ft in 3 days? Features: {len(feats)} "
        f"(chosen in step 4). Train {len(train):,} days ({int(y_tr.sum())} flood), test {len(test):,} days "
        f"({int(y_te.sum())} flood).\n\n"
        "Main metric **F2**: recall counts twice as much as precision, because a missed flood costs more than a "
        "false alarm. Accuracy is misleading here: always saying 'no flood' is right "
        f"{tables['test'].loc['Majority class', 'accuracy']:.1%} of the time but catches no flood.\n\n"
        f"## Train cross-validation\n{fmt(tables['cv'])}\n\nBest baseline by CV F2: **{best}**.\n\n"
        f"## Train set (fit check)\n{fmt(tables['train'])}\n\n## Test 2021–2025\n{fmt(tables['test'])}\n\n"
        "![metrics](figures/baseline_metrics.png)\n\n![confusion matrices](figures/baseline_confusion_matrices.png)\n")
    pd.set_option("display.width", 200)
    print("CV:"); print(tables["cv"][cols].astype(float).round(3))
    print("TEST:"); print(tables["test"][cols].astype(float).round(3))
    return tables


if __name__ == "__main__":
    main()
