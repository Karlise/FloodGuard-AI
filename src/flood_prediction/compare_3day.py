"""Step 9 - FINAL 3-day model: baseline vs 3 challengers.

Task   : flood in 3 days (mean river level on day t+3 >= 42 ft), data from flood_prediction.horizon3
Models : 1. Logistic Regression  (BASELINE)
         2. Random Forest        (challenger)
         3. Gradient Boosting    (challenger)
         4. Linear trend rule    (challenger, no training: level today + 3 x 1-day change >= 42 ft)
         the 3 ML models use the same 16 past-only features.
Fair procedure (fixed before looking at test):
  * settings tuned with GridSearchCV + TimeSeriesSplit on TRAIN (gap = 3 days, score = average precision)
  * warning threshold = best F1 with recall >= 0.90 on out-of-fold TRAIN predictions
    (the linear trend rule has no threshold; it is scored on the same CV folds)
  * DECISION RULE: keep the baseline unless a challenger has train-CV recall >= 0.90 AND
    a train-CV F1 more than 0.01 higher than the baseline
  * then each model is evaluated once on train (fit check) and test
Outputs: models/flood_model_3day.joblib (+ metadata), reports/compare_3day/*.csv,
         reports/compare_3day_report.md, reports/figures/compare_3day_{metrics,confusion_matrices}.png
Run:  PYTHONPATH=src .venv/bin/python -m flood_prediction.compare_3day
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from flood_prediction.config import FEATURES, FIGURES_DIR, MODELS_DIR, REPORTS_DIR, SEED
from flood_prediction.plots import metrics_bars
from flood_prediction.horizon3 import HORIZON, OUT_DATA, TARGET3, build_dataset, draw_cm, rule_predict, scores

OUT = REPORTS_DIR / "compare_3day"
MIN_RECALL, MARGIN = 0.90, 0.01
THRESHOLDS = np.round(np.arange(0.02, 0.99, 0.02), 2)
BASELINE = "Logistic Regression"
MODELS = {
    "Logistic Regression": (Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(
        max_iter=5000, class_weight="balanced", random_state=SEED))]), {"model__C": [0.01, 0.1, 1, 10]}),
    "Random Forest": (RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=SEED),
                      {"max_depth": [4, 8, None], "min_samples_leaf": [5, 20]}),
    "Gradient Boosting": (HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
                          {"max_depth": [2, 3], "learning_rate": [0.03, 0.1], "max_iter": [100, 300]}),
}
RULES = {"Linear trend rule": "trend"}          # no training; see horizon3.rule_predict
CANDIDATES = list(MODELS) + list(RULES)


def main():
    for d in (OUT, FIGURES_DIR, MODELS_DIR): d.mkdir(parents=True, exist_ok=True)
    if (OUT_DATA / "train.csv").exists():
        train = pd.read_csv(OUT_DATA / "train.csv", parse_dates=["date"])
        test = pd.read_csv(OUT_DATA / "test.csv", parse_dates=["date"])
    else:
        train, test, _ = build_dataset()
    X_tr, y_tr, X_te, y_te = train[FEATURES], train[TARGET3], test[FEATURES], test[TARGET3]
    cv = TimeSeriesSplit(n_splits=4, gap=HORIZON)

    cv_rows, fitted, info = [], {}, {}
    for name, (est, grid) in MODELS.items():
        search = GridSearchCV(est, grid, scoring="average_precision", cv=cv, n_jobs=-1).fit(X_tr, y_tr)
        ys, ps = [], []
        for a, b in cv.split(X_tr):
            m = clone(search.best_estimator_).fit(X_tr.iloc[a], y_tr.iloc[a])
            ys.append(y_tr.iloc[b].to_numpy()); ps.append(m.predict_proba(X_tr.iloc[b])[:, 1])
        yo, po = np.concatenate(ys), np.concatenate(ps)
        curve = pd.DataFrame([{"threshold": t, **scores(yo, (po >= t).astype(int))} for t in THRESHOLDS])
        ok = curve[curve.recall >= MIN_RECALL]
        thr = float((ok if len(ok) else curve).sort_values(["f1", "threshold"], ascending=[False, False]).iloc[0].threshold)
        cv_rows.append({"model": name, "threshold": thr, **scores(yo, (po >= thr).astype(int))})
        fitted[name] = search.best_estimator_.fit(X_tr, y_tr)
        info[name] = {"threshold": thr, "params": {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
                                                   for k, v in search.best_params_.items()}}
    for name, kind in RULES.items():
        ys, ps = [], []
        for a, b in cv.split(X_tr):
            ys.append(y_tr.iloc[b].to_numpy()); ps.append(rule_predict(X_tr.iloc[b], kind))
        cv_rows.append({"model": name, "threshold": None, **scores(np.concatenate(ys), np.concatenate(ps))})
        info[name] = {"threshold": None, "params": {"rule": f"stage_ft + {HORIZON} x stage_change_1d >= 42 ft"}}
    cv_table = pd.DataFrame(cv_rows).set_index("model")

    # decision (train CV only)
    base_f1 = cv_table.loc[BASELINE, "f1"]
    better = cv_table[(cv_table.index != BASELINE) & (cv_table.recall >= MIN_RECALL) & (cv_table.f1 > base_f1 + MARGIN)]
    chosen = better.f1.idxmax() if len(better) else BASELINE
    reason = (f"{chosen} beats the baseline by {cv_table.loc[chosen, 'f1'] - base_f1:.3f} F1 in train CV"
              if chosen != BASELINE else
              "no challenger beat the baseline by more than 0.01 F1 with recall >= 0.90 in train CV -> keep the baseline")

    def predict(n, X):
        if n in RULES:
            return rule_predict(X, RULES[n])
        return (fitted[n].predict_proba(X)[:, 1] >= info[n]["threshold"]).astype(int)

    pred = {n: {"train": predict(n, X_tr), "test": predict(n, X_te)} for n in CANDIDATES}
    train_table = pd.DataFrame([{"model": n, **scores(y_tr, pred[n]["train"])} for n in CANDIDATES]).set_index("model")
    test_table = pd.DataFrame([{"model": n, **scores(y_te, pred[n]["test"])} for n in CANDIDATES]).set_index("model")
    for t, f in ((cv_table, "cv_train"), (train_table, "train"), (test_table, "test")):
        t.round(4).to_csv(OUT / f"{f}_metrics.csv")
    pd.DataFrame({"date": test.date, "actual": y_te, **{n: pred[n]["test"] for n in CANDIDATES},
                  **{f"{n} probability": fitted[n].predict_proba(X_te)[:, 1].round(4) for n in MODELS}}
                 ).to_csv(OUT / "test_predictions.csv", index=False)

    # save the chosen model
    if chosen in fitted:
        joblib.dump(fitted[chosen], MODELS_DIR / "flood_model_3day.joblib")
    else:                                   # a rule needs no model file
        (MODELS_DIR / "flood_model_3day.joblib").unlink(missing_ok=True)
    meta = {"model": chosen, "role": "baseline" if chosen == BASELINE else "challenger", "decision": reason,
            "horizon_days": HORIZON, "target": TARGET3, "features": FEATURES,
            "decision_threshold": info[chosen]["threshold"], "settings": info[chosen]["params"],
            "cv_train": cv_table.loc[chosen, ["recall", "precision", "f1", "FN", "FP"]].to_dict(),
            "train": train_table.loc[chosen].to_dict(), "test": test_table.loc[chosen].to_dict(),
            "model_file": "models/flood_model_3day.joblib" if chosen in fitted else None,
            "all_models": {n: info[n] for n in CANDIDATES}}
    (MODELS_DIR / "flood_model_3day_metadata.json").write_text(json.dumps(meta, indent=2, default=float))

    # confusion matrices: 3 models x (train, test)
    fig, axes = plt.subplots(len(CANDIDATES), 2, figsize=(10, 4.3 * len(CANDIDATES)))
    for row, n in enumerate(CANDIDATES):
        tag = " (BASELINE)" if n == BASELINE else ""
        mark = "  ✓ chosen" if n == chosen else ""
        draw_cm(axes[row, 0], train_table.loc[n], f"{n}{tag} - TRAIN{mark}")
        draw_cm(axes[row, 1], test_table.loc[n], f"{n}{tag} - TEST{mark}")
    fig.suptitle(f"Flood in 3 days: {len(CANDIDATES)} models, train (left) vs test (right)", x=0.01, ha="left", fontsize=12)
    plt.tight_layout(); fig.savefig(FIGURES_DIR / "compare_3day_confusion_matrices.png", dpi=140); plt.close(fig)

    # accuracy / precision / recall / F1 side by side: train CV (decision) and test
    metrics_bars([("Train cross-validation (used to decide)", cv_table), ("Test 2021–2025 (used once)", test_table)],
                 FIGURES_DIR / "compare_3day_metrics.png",
                 f"Flood in 3 days: accuracy, precision, recall and F1 - chosen: {chosen}", chosen=chosen)
    (FIGURES_DIR / "compare_3day_f1.png").unlink(missing_ok=True)      # replaced by the chart above

    cols = ["accuracy", "recall", "precision", "f1", "TP", "FN", "FP", "TN"]
    fmt = lambda t: "```\n" + t[cols].round(3).to_string() + "\n```"
    (REPORTS_DIR / "compare_3day_report.md").write_text(
        f"# Flood in 3 days: final model comparison ({len(CANDIDATES)} models)\n\n"
        f"Train {len(train)} days ({int(y_tr.sum())} flood) · Test {len(test)} days ({int(y_te.sum())} flood) · "
        "16 features for the ML models; the linear trend rule uses level and 1-day change.\n\n"
        f"**Decision:** {chosen}. {reason}.\n\n"
        "## Train cross-validation (used to decide)\n" + fmt(cv_table) +
        "\n\n## Train set (fit check)\n" + fmt(train_table) + "\n\n## Test 2021–2025 (used once)\n" + fmt(test_table) +
        "\n\n## Settings\n" + "\n".join(f"- **{n}**: {info[n]['params']}, threshold {info[n]['threshold']}" for n in CANDIDATES) +
        "\n\n![metrics](figures/compare_3day_metrics.png)\n\n![confusion matrices](figures/compare_3day_confusion_matrices.png)\n")

    pd.set_option("display.width", 200); pd.set_option("display.max_columns", None)
    print("TRAIN CV:"); print(cv_table[["threshold"] + cols].round(3))
    print("\nTRAIN:"); print(train_table[cols].round(3))
    print("\nTEST:"); print(test_table[cols].round(3))
    print("\nsettings:", {n: info[n] for n in CANDIDATES})
    print(f"\nDECISION: {chosen} - {reason}")
    return {"chosen": chosen, "reason": reason, "cv": cv_table, "train": train_table, "test": test_table, "info": info}


if __name__ == "__main__":
    main()
