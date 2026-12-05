"""Step 6 - FINAL model: baseline vs 3 challengers for the 3-day flood warning (Class 4).

Candidates (same chosen features for the 3 ML models):
    1. Logistic Regression  BASELINE (tuned)
    2. Random Forest        challenger
    3. Gradient Boosting    challenger
    4. Linear trend rule    challenger without training: level + 3 x (1-day change) >= 42 ft
Fair procedure, fixed before looking at the test years:
    * settings tuned with GridSearchCV + TimeSeriesSplit on TRAIN (gap = 3 days, score = average precision)
    * warning threshold = best F2 on out-of-fold TRAIN predictions
    * DECISION RULE: keep the baseline unless a challenger's train-CV F2 is more than 0.01 higher
    * each model is then scored once on train (fit check) and on test 2021-2025
    * lead time: for each real flood in the test years, how many days of notice did the model give?
Outputs: models/floodguard_model.joblib + floodguard_model_metadata.json (used by the web app),
         reports/model_selection/*.csv, reports/model_selection_report.md,
         reports/figures/model_selection_{metrics,confusion_matrices}.png, final_model_confusion_matrix.png
Run:  PYTHONPATH=src .venv/bin/python -m flood_prediction.model_selection
"""
import json
from datetime import date

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from flood_prediction.config import (BETA, FEATURE_REPORT, FEATURES_DIR, FIGURES_DIR, FLOOD_STAGE_FT, HORIZON,
                                     MODEL_FILE, MODEL_META, MODELS_DIR, PROCESSED_DIR, PROJECT_NAME, REPORTS_DIR,
                                     SEED, SITE, TARGET)
from flood_prediction.evaluation import (COUNT_COLS, METRIC_COLS, best_threshold, cv_rule, cv_splitter, draw_cm,
                                         lead_time, oof_probabilities, rule_predict, scores)
from flood_prediction.plots import metrics_bars

OUT = REPORTS_DIR / "model_selection"
MARGIN = 0.01
BASELINE = "Logistic Regression"
MODELS = {
    "Logistic Regression": (Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(
        max_iter=5000, class_weight="balanced", random_state=SEED))]), {"model__C": [0.01, 0.1, 1, 10]}),
    "Random Forest": (RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=SEED),
                      {"max_depth": [4, 8, None], "min_samples_leaf": [5, 20]}),
    "Gradient Boosting": (HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
                          {"max_depth": [2, 3], "learning_rate": [0.03, 0.1], "max_iter": [100, 300]}),
}
RULES = {"Linear trend rule": "trend"}
CANDIDATES = list(MODELS) + list(RULES)


def main():
    for d in (OUT, FIGURES_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    feats = json.loads(FEATURE_REPORT.read_text())["chosen_features"]
    train = pd.read_csv(FEATURES_DIR / "train.csv", parse_dates=["date"])
    test = pd.read_csv(FEATURES_DIR / "test.csv", parse_dates=["date"])
    X_tr, y_tr, X_te, y_te = train[feats], train[TARGET], test[feats], test[TARGET]

    cv_rows, fitted, info = {}, {}, {}
    for name, (est, grid) in MODELS.items():
        search = GridSearchCV(est, grid, scoring="average_precision", cv=cv_splitter(), n_jobs=-1).fit(X_tr, y_tr)
        yo, po = oof_probabilities(search.best_estimator_, X_tr, y_tr)
        thr, _ = best_threshold(yo, po)
        cv_rows[name] = {"threshold": thr, **scores(yo, po >= thr)}
        fitted[name] = search.best_estimator_.fit(X_tr, y_tr)
        info[name] = {"threshold": thr, "params": {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
                                                   for k, v in search.best_params_.items()}}
        print(f"{name:20s} CV F2 {cv_rows[name]['f2']:.3f} (threshold {thr})")
    for name, kind in RULES.items():
        cv_rows[name] = {"threshold": None, **cv_rule(X_tr, y_tr, kind)}
        info[name] = {"threshold": None, "params": {"rule": f"stage_ft + {HORIZON} x stage_change_1d >= 42 ft"}}
    cv_table = pd.DataFrame(cv_rows).T.loc[CANDIDATES]

    # decision (train CV only)
    base_f2 = float(cv_table.loc[BASELINE, "f2"])
    better = cv_table[(cv_table.index != BASELINE) & (cv_table.f2.astype(float) > base_f2 + MARGIN)]
    chosen = better.f2.astype(float).idxmax() if len(better) else BASELINE
    reason = (f"{chosen} beats the baseline by {float(cv_table.loc[chosen, 'f2']) - base_f2:.3f} train-CV F2"
              if chosen != BASELINE else
              f"no challenger beat the baseline's train-CV F2 ({base_f2:.3f}) by more than {MARGIN}, so the "
              "baseline is kept")

    def predict(n, X):
        if n in RULES:
            return rule_predict(X, RULES[n])
        return (fitted[n].predict_proba(X)[:, 1] >= info[n]["threshold"]).astype(int)

    pred = {n: {"train": predict(n, X_tr), "test": predict(n, X_te)} for n in CANDIDATES}
    train_table = pd.DataFrame({n: scores(y_tr, pred[n]["train"]) for n in CANDIDATES}).T
    test_table = pd.DataFrame({n: scores(y_te, pred[n]["test"]) for n in CANDIDATES}).T
    for t, f in ((cv_table, "cv_train"), (train_table, "train"), (test_table, "test")):
        t.rename_axis("model").astype(float).round(4).to_csv(OUT / f"{f}_metrics.csv")
    pd.DataFrame({"date": test.date, "actual": y_te, **{n: pred[n]["test"] for n in CANDIDATES},
                  **{f"{n} probability": fitted[n].predict_proba(X_te)[:, 1].round(4) for n in MODELS}}
                 ).to_csv(OUT / "test_predictions.csv", index=False, date_format="%Y-%m-%d")

    # the web app adds one safety rule: if the river is ALREADY at or above flood stage, it always warns
    app = {part: scores(y, np.maximum(pred[chosen][part], (X["stage_ft"] >= FLOOD_STAGE_FT).astype(int)))
           for part, X, y in (("train", X_tr, y_tr), ("test", X_te, y_te))}

    # lead time on the real floods of the test years
    daily = pd.read_csv(PROCESSED_DIR / "daily_observations.csv", parse_dates=["date"]).set_index("date")
    events = lead_time(test.date, pred[chosen]["test"], daily.stage_ft)
    events.to_csv(OUT / "test_flood_events_lead_time.csv", index=False)

    # save the chosen model + everything the web app needs
    if chosen in fitted:
        joblib.dump(fitted[chosen], MODEL_FILE)
    hist = daily.loc[:"2020-12-31"]
    meta = {
        "project": PROJECT_NAME, "model": chosen, "role": "baseline" if chosen == BASELINE else "challenger",
        "model_version": f"{date.today():%Y.%m.%d}", "decision": reason, "station": SITE,
        "horizon_days": HORIZON, "target": TARGET, "flood_stage_ft": FLOOD_STAGE_FT,
        "features": feats, "decision_threshold": info[chosen]["threshold"], "settings": info[chosen]["params"],
        "main_metric": f"F{BETA}", "trained_on": "2000-2020 (train years)",
        "input_ranges_seen_in_training": {
            "level_ft": [round(float(hist.stage_ft.min()), 2), round(float(hist.stage_ft.max()), 2)],
            "daily_level_change_ft": round(float(hist.stage_ft.diff().abs().max()), 2),
            "flow_cfs": [round(float(hist.discharge_cfs.min())), round(float(hist.discharge_cfs.max()))],
            "daily_flow_growth": [round(float(v), 3) for v in np.log(hist.discharge_cfs / hist.discharge_cfs.shift(1))
                                  .quantile([0, 1])]},
        "cv_train": {k: round(float(v), 4) for k, v in cv_table.loc[chosen].items() if v is not None},
        "train": {k: round(float(v), 4) for k, v in train_table.loc[chosen].items()},
        "test": {k: round(float(v), 4) for k, v in test_table.loc[chosen].items()},
        "app_flooding_now_rule": {"rule": f"warn whenever the last reading is >= {FLOOD_STAGE_FT:g} ft",
                                  **{part: {k: round(float(v), 4) for k, v in sc.items()} for part, sc in app.items()}},
        "test_flood_events": [{k: (str(v) if isinstance(v, date) else v) for k, v in row.items()}
                              for row in events.astype(object).where(events.notna(), None).to_dict("records")],
        "model_file": MODEL_FILE.name if chosen in fitted else None,
        "all_candidates": {n: info[n] for n in CANDIDATES},
    }
    MODEL_META.write_text(json.dumps(meta, indent=2, default=str))

    # charts
    fig, axes = plt.subplots(len(CANDIDATES), 2, figsize=(10, 4.3 * len(CANDIDATES)))
    for row, n in enumerate(CANDIDATES):
        tag = " (BASELINE)" if n == BASELINE else ""
        mark = "  ✓ chosen" if n == chosen else ""
        draw_cm(axes[row, 0], train_table.loc[n], f"{n}{tag} - TRAIN{mark}")
        draw_cm(axes[row, 1], test_table.loc[n], f"{n}{tag} - TEST{mark}")
    fig.suptitle(f"Flood in 3 days: {len(CANDIDATES)} models, train (left) vs test (right)", x=0.01, ha="left",
                 fontsize=12)
    plt.tight_layout(); fig.savefig(FIGURES_DIR / "model_selection_confusion_matrices.png", dpi=130); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    draw_cm(axes[0], train_table.loc[chosen], "TRAIN 2000–2020")
    draw_cm(axes[1], test_table.loc[chosen], "TEST 2021–2025")
    fig.suptitle(f"Final model: {chosen} (threshold {info[chosen]['threshold']})", x=0.01, ha="left", fontsize=12)
    plt.tight_layout(); fig.savefig(FIGURES_DIR / "final_model_confusion_matrix.png", dpi=160); plt.close(fig)
    metrics_bars([("Train cross-validation (used to decide)", cv_table), ("Test 2021–2025 (used once)", test_table)],
                 FIGURES_DIR / "model_selection_metrics.png",
                 f"Flood in 3 days: accuracy, precision, recall, F1 and F2 - chosen: {chosen}", chosen=chosen)

    cols = METRIC_COLS + COUNT_COLS
    fmt = lambda t: "```\n" + t[cols].astype(float).round(3).to_string() + "\n```"
    (REPORTS_DIR / "model_selection_report.md").write_text(
        f"# {PROJECT_NAME}: final model comparison (Class 4)\n\n"
        f"Train {len(train):,} days ({int(y_tr.sum())} flood) · Test {len(test):,} days ({int(y_te.sum())} flood) · "
        f"{len(feats)} features for the ML models; the linear trend rule uses level and 1-day change.\n"
        "Main metric **F2** (recall counts twice as much as precision).\n\n"
        f"**Decision:** {chosen}. {reason}.\n\n"
        "## Train cross-validation (used to decide)\n" + fmt(cv_table) +
        "\n\n## Train set (fit check)\n" + fmt(train_table) + "\n\n## Test 2021–2025 (used once)\n" + fmt(test_table) +
        "\n\n## Lead time on the real floods of 2021–2025 (chosen model)\n```\n" + events.to_string(index=False) +
        "\n```\n\n## The web app's safety rule\nIf the last reading is already at or above 42 ft the app always "
        "warns (the river is flooding now). Model + rule on test 2021–2025: " +
        ", ".join(f"{k} {app['test'][k]:.3f}" for k in ("precision", "recall", "f1", "f2")) +
        f", false alarms {app['test']['FP']}, missed {app['test']['FN']}.\n\n## Settings\n" +
        "\n".join(f"- **{n}**: {info[n]['params']}, threshold {info[n]['threshold']}" for n in CANDIDATES) +
        "\n\n![metrics](figures/model_selection_metrics.png)\n\n"
        "![confusion matrices](figures/model_selection_confusion_matrices.png)\n")

    pd.set_option("display.width", 200); pd.set_option("display.max_columns", None)
    print("\nTRAIN CV:"); print(cv_table[["threshold"] + cols])
    print("\nTEST:"); print(test_table[cols].astype(float).round(3))
    print("\nLEAD TIME:"); print(events.to_string(index=False))
    print(f"\nDECISION: {chosen} - {reason}")
    print("APP (model + flooding-now rule), test:", {k: round(float(v), 3) for k, v in app["test"].items()})
    return {"chosen": chosen, "reason": reason, "cv": cv_table, "train": train_table, "test": test_table,
            "info": info, "events": events}


if __name__ == "__main__":
    main()
