"""Step 6 - compare models against the baseline and choose the model to use (Week 1 / Class 4).

Fair procedure (decided BEFORE looking at test):
  1. Tune each ML model's settings with GridSearchCV + TimeSeriesSplit on TRAIN only
     (score = average precision, which does not depend on a threshold).
  2. Choose each model's decision threshold from out-of-fold predictions on TRAIN only:
     highest F1 among thresholds with recall >= 0.95 (missing a flood is the costliest error).
  3. SELECTION RULE: highest train-CV F1 among models with train-CV recall >= 0.95.
     If two models are within 0.01 F1, the simpler one wins.
  4. Only then: evaluate every model once on TEST.
The best ML model (tuned Logistic Regression) is saved as models/flood_model.joblib for the API.
Outputs: models/flood_model*, reports/model_selection/*.csv, reports/model_selection_report.md,
         reports/figures/model_selection_*.png
Run:  PYTHONPATH=src .venv/bin/python -m flood_prediction.model_selection
"""
import json
import platform
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from flood_prediction.plots import metrics_bars
from flood_prediction.config import FIGURES_DIR, FINAL_DIR, MODELS_DIR, REPORTS_DIR, SITE

DATA, MODELS, RESULTS, FIGS = FINAL_DIR, MODELS_DIR, REPORTS_DIR / "model_selection", FIGURES_DIR
FEATURES = ["stage_ft", "stage_change_1d", "day_of_year_cos", "day_of_year_sin"]
TARGET, FLOOD_STAGE_FT, SEED = "flood_stage_next_day", 42.0, 42
MIN_RECALL, TIE = 0.95, 0.01
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.05), 2)

def main():
    MODELS.mkdir(parents=True, exist_ok=True); RESULTS.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(DATA / "train.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    test = pd.read_csv(DATA / "test.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    assert train.date.max() < test.date.min()
    X_tr, y_tr, X_te, y_te = train[FEATURES], train[TARGET], test[FEATURES], test[TARGET]
    cv = TimeSeriesSplit(n_splits=4, gap=1)


    def scores(y, p):
        tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
        return {"accuracy": accuracy_score(y, p), "recall": recall_score(y, p, zero_division=0),
                "precision": precision_score(y, p, zero_division=0), "f1": f1_score(y, p, zero_division=0),
                "TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn)}


    def rule_predict(X, trend):
        return ((X["stage_ft"] + (X["stage_change_1d"] if trend else 0)) >= FLOOD_STAGE_FT).astype(int).to_numpy()


    def scaled(model):
        return Pipeline([("scale", StandardScaler()), ("model", model)])


    # ---------- candidates ----------
    # (name, complexity rank, estimator, param grid). Rules have no estimator.
    CANDIDATES = [
        ("Persistence rule", 0, None, None),
        ("Linear trend rule", 0, None, None),
        ("Logistic Regression", 1, scaled(LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED)),
         {"model__C": [0.01, 0.1, 1, 10, 100]}),
        ("Decision Tree", 2, DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
         {"max_depth": [2, 3, 4, 6, 8], "min_samples_leaf": [5, 20, 50]}),
        ("KNN", 3, scaled(KNeighborsClassifier()),
         {"model__n_neighbors": [5, 15, 31, 61], "model__weights": ["uniform", "distance"]}),
        ("Random Forest", 4, RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=SEED),
         {"max_depth": [4, 8, None], "min_samples_leaf": [5, 20]}),
        ("Gradient Boosting", 5, HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
         {"max_depth": [2, 3, 5], "learning_rate": [0.03, 0.1], "max_iter": [100, 300]}),
    ]

    cv_rows, fitted, thresholds, best_params, oof_curves = [], {}, {}, {}, {}
    for name, rank, est, grid in CANDIDATES:
        t0 = time.time()
        if est is None:                                  # fixed rules: just score on the same CV folds
            ys, ps = [], []
            for a, b in cv.split(X_tr):
                ys.append(y_tr.iloc[b].to_numpy()); ps.append(rule_predict(X_tr.iloc[b], trend="trend" in name.lower()))
            s = scores(np.concatenate(ys), np.concatenate(ps))
            thresholds[name] = None
        else:
            # step 1: tune settings (threshold-free score)
            search = GridSearchCV(est, grid, scoring="average_precision", cv=cv, n_jobs=-1).fit(X_tr, y_tr)
            best_params[name] = search.best_params_
            # step 2: out-of-fold probabilities with the chosen settings -> pick threshold
            ys, probs = [], []
            for a, b in cv.split(X_tr):
                m = clone(search.best_estimator_).fit(X_tr.iloc[a], y_tr.iloc[a])
                ys.append(y_tr.iloc[b].to_numpy()); probs.append(m.predict_proba(X_tr.iloc[b])[:, 1])
            y_oof, p_oof = np.concatenate(ys), np.concatenate(probs)
            curve = pd.DataFrame([{"threshold": t, **scores(y_oof, (p_oof >= t).astype(int))} for t in THRESHOLDS])
            oof_curves[name] = curve
            ok = curve[curve.recall >= MIN_RECALL]
            best = (ok if len(ok) else curve).sort_values(["f1", "threshold"], ascending=[False, False]).iloc[0]
            thresholds[name] = float(best.threshold)
            s = scores(y_oof, (p_oof >= thresholds[name]).astype(int))
            fitted[name] = search.best_estimator_.fit(X_tr, y_tr)   # refit on ALL train
        cv_rows.append({"model": name, "complexity": rank, "threshold": thresholds[name], **s,
                        "seconds": round(time.time() - t0, 1)})
        print(f"{name:20s} CV F1={s['f1']:.3f} recall={s['recall']:.3f} FN={s['FN']} FP={s['FP']} "
              f"threshold={thresholds[name]}")

    # Logistic Regression exactly as in the baseline (C=1, threshold 0.5) for reference
    base = scaled(LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED))
    ys, ps = [], []
    for a, b in cv.split(X_tr):
        ys.append(y_tr.iloc[b].to_numpy()); ps.append(clone(base).fit(X_tr.iloc[a], y_tr.iloc[a]).predict(X_tr.iloc[b]))
    cv_rows.insert(2, {"model": "Baseline LR (Class 3)", "complexity": 1, "threshold": 0.5,
                       **scores(np.concatenate(ys), np.concatenate(ps)), "seconds": 0})
    fitted["Baseline LR (Class 3)"] = clone(base).fit(X_tr, y_tr); thresholds["Baseline LR (Class 3)"] = 0.5

    cv_table = pd.DataFrame(cv_rows).set_index("model")
    cv_table.round(4).to_csv(RESULTS / "cv_train_comparison.csv")

    # ---------- selection (train CV only) ----------
    eligible = cv_table[(cv_table.recall >= MIN_RECALL) & (cv_table.index != "Baseline LR (Class 3)")]
    top_f1 = eligible.f1.max()
    near = eligible[eligible.f1 >= top_f1 - TIE].sort_values(["complexity", "f1"], ascending=[True, False])
    CHOSEN = near.index[0]
    print(f"\nSELECTED (train CV): {CHOSEN}  (top CV F1 {top_f1:.3f}; within {TIE}: {list(near.index)})")


    # ---------- evaluate every model once on TRAIN (fit check) and TEST ----------
    def predict(name, X):
        if name in ("Persistence rule", "Linear trend rule"):
            return rule_predict(X, trend="trend" in name.lower())
        return (fitted[name].predict_proba(X)[:, 1] >= thresholds[name]).astype(int)


    order = list(cv_table.index)
    train_table = pd.DataFrame([{"model": n, **scores(y_tr, predict(n, X_tr))} for n in order]).set_index("model")
    test_table = pd.DataFrame([{"model": n, **scores(y_te, predict(n, X_te))} for n in order]).set_index("model")
    new_flood = ((y_te == 1) & (test.flood_stage_today == 0)).to_numpy()
    test_table["new_floods_caught"] = [int((predict(n, X_te)[new_flood] == 1).sum()) for n in order]
    train_table.round(4).to_csv(RESULTS / "train_comparison.csv")
    test_table.round(4).to_csv(RESULTS / "test_comparison.csv")
    pd.DataFrame({"date": test.date, "actual": y_te, **{n: predict(n, X_te) for n in order}}).to_csv(
        RESULTS / "test_predictions_all_models.csv", index=False)

    # ---------- save the chosen model ----------
    meta = {"chosen_model": CHOSEN, "selection_rule": f"max train-CV F1 with recall >= {MIN_RECALL}; "
            f"within {TIE} F1 the simpler model wins", "features": FEATURES, "target": TARGET,
            "decision_threshold": thresholds[CHOSEN], "best_params": best_params.get(CHOSEN),
            "cv_train": cv_table.loc[CHOSEN, ["recall", "precision", "f1", "FN", "FP"]].to_dict(),
            "test": test_table.loc[CHOSEN, ["recall", "precision", "f1", "TP", "FN", "FP", "TN"]].to_dict(),
            "all_best_params": {k: {p: (v if not isinstance(v, (np.integer, np.floating)) else v.item())
                                    for p, v in d.items()} for k, d in best_params.items()},
            "all_thresholds": thresholds,
            "python": platform.python_version(), "scikit_learn": sklearn.__version__}
    if CHOSEN in fitted:
        meta["model_file"] = "models/flood_model.joblib"
    else:
        meta["model_file"] = None
        meta["rule"] = ("flood tomorrow if stage_ft + stage_change_1d >= 42.0" if "trend" in CHOSEN.lower()
                        else "flood tomorrow if stage_ft >= 42.0")
    best_ml = cv_table.drop(index=["Persistence rule", "Linear trend rule", "Baseline LR (Class 3)"]).f1.idxmax()
    joblib.dump(fitted[best_ml], MODELS / "flood_model.joblib")          # model served by the API
    meta["best_ml_model"] = {"name": best_ml, "threshold": thresholds[best_ml], "file": "models/flood_model.joblib"}
    (MODELS / "model_selection_metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    # metadata the API reads next to models/flood_model.joblib
    t = test_table.loc[best_ml]
    api_meta = {
        "model_name": f"{best_ml} (tuned)", "model_version": "1.0.0", "features": FEATURES,
        "decision_threshold": thresholds[best_ml], "flood_stage_ft": FLOOD_STAGE_FT,
        "station": f"USGS {SITE}, Ohio River at Cannelton Dam, Indiana",
        "trained_on": f"{train.date.min().date()} to {train.date.max().date()}",
        "settings": {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
                     for k, v in best_params[best_ml].items()},
        "training_ranges": {c: [round(float(X_tr[c].min()), 2), round(float(X_tr[c].max()), 2)]
                            for c in ("stage_ft", "stage_change_1d")},
        "test_2021_2025": {k: (round(float(t[k]), 3) if k in ("recall", "precision", "f1") else int(t[k]))
                           for k in ("recall", "precision", "f1", "TP", "FN", "FP", "TN")},
    }
    (MODELS / "flood_model_metadata.json").write_text(json.dumps(api_meta, indent=2))

    # ---------- figures ----------
    INK, MUTED, BLUE, ORANGE = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834"
    SEQ = LinearSegmentedColormap.from_list("seq", ["#f0efec", "#9ec5f4", "#2a78d6", "#104281"])
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})

    # accuracy / precision / recall / F1 for every model: train-CV (used to choose) vs test (final check)
    metrics_bars([("Train cross-validation (used to choose)", cv_table), ("Test 2021–2025 (final check)", test_table)],
                 FIGS / "model_selection_metrics.png",
                 f"Next-day models: accuracy, precision, recall and F1 - chosen: {CHOSEN}", chosen=CHOSEN,
                 rotate=20, per_model=1.9)
    (FIGS / "model_selection_f1_comparison.png").unlink(missing_ok=True)     # replaced by the chart above

    # missed floods vs false alarms on test
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for n in order:
        r = test_table.loc[n]
        ax.scatter(r.FP, r.FN, s=70, color=ORANGE if n == CHOSEN else BLUE, zorder=3)
        ax.annotate(n, (r.FP, r.FN), xytext=(6, 4), textcoords="offset points", fontsize=8.5, color=INK)
    ax.set_xlabel("False alarms (FP) on test"); ax.set_ylabel("Missed flood days (FN) on test")
    ax.set_title("Trade-off on test: bottom-left is best", loc="left", fontsize=11, color=INK)
    ax.grid(color="#e1e0d9", lw=0.6); ax.set_axisbelow(True)
    plt.tight_layout(); fig.savefig(FIGS / "model_selection_errors_tradeoff_test.png", dpi=150); plt.close(fig)


    def draw_cm(ax, r, title):
        cm = np.array([[r.TN, r.FP], [r.FN, r.TP]]).astype(int)
        ax.imshow(np.log1p(cm), cmap=SEQ, vmin=0, vmax=np.log1p(cm.sum()))
        lab = [["TN", "FP\nfalse alarm"], ["FN\nmissed flood", "TP\ncaught flood"]]
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n{lab[i][j]}", ha="center", va="center", fontsize=10,
                        color="#ffffff" if np.log1p(cm[i, j]) > np.log1p(cm.sum()) * 0.6 else INK)
        ax.set_xticks([0, 1], ["No flood", "Flood"]); ax.set_yticks([0, 1], ["No flood", "Flood"])
        ax.set_xlabel("Predicted", color=MUTED); ax.set_ylabel("Actual", color=MUTED)
        ax.set_title(f"{title}\nrecall {r.recall:.2f} · precision {r.precision:.2f} · F1 {r.f1:.2f}",
                     loc="left", fontsize=9.5, color=INK)
        for s in ax.spines.values(): s.set_visible(False)


    ml_models = [n for n in order if n not in ("Persistence rule", "Linear trend rule")]
    for part, table, label in [("train", train_table, "TRAIN 2000–2020"), ("test", test_table, "TEST 2021–2025")]:
        n = len(ml_models); cols = 3; rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.4 * rows))
        for ax in axes.ravel()[n:]: ax.axis("off")
        for ax, name in zip(axes.ravel(), ml_models):
            draw_cm(ax, table.loc[name], f"{name} (thr {thresholds[name]})")
        fig.suptitle(f"ML models - confusion matrices on {label}", x=0.01, ha="left", fontsize=12, color=INK)
        plt.tight_layout(); fig.savefig(FIGS / f"model_selection_confusion_matrices_{part}.png", dpi=130); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4))
    draw_cm(axes[0], train_table.loc[CHOSEN], f"{CHOSEN} - TRAIN")
    draw_cm(axes[1], test_table.loc[CHOSEN], f"{CHOSEN} - TEST")
    fig.suptitle("Chosen model: train vs test", x=0.01, ha="left", fontsize=12, color=INK)
    plt.tight_layout(); fig.savefig(FIGS / "model_selection_confusion_matrix_chosen.png", dpi=150); plt.close(fig)

    # ---------- report ----------
    def md(t, cols):
        out = "| Model | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n"
        for name, r in t.iterrows():
            cells = []
            for c in cols:
                v = r[c]
                if v is None or (isinstance(v, float) and np.isnan(v)): cells.append("–")
                elif c in ("recall", "precision", "f1", "accuracy"): cells.append(f"{v:.3f}")
                elif isinstance(v, (int, np.integer)) or float(v).is_integer(): cells.append(f"{int(v)}")
                else: cells.append(f"{v}")
            out += f"| {'**'+name+'**' if name == CHOSEN else name} | " + " | ".join(cells) + " |\n"
        return out

    report = f"""# Model selection report (Week 1 / Class 4)

    Same dataset and features as the baseline: {", ".join(FEATURES)}.
    Train 2000–2020 ({len(train):,} days, {int(y_tr.sum())} flood days) · Test 2021–2025 ({len(test):,} days, {int(y_te.sum())} flood days).

    **Selection rule (fixed before testing):** highest train-CV F1 among models with train-CV recall ≥ {MIN_RECALL};
    within {TIE} F1 the simpler model wins. Settings tuned with GridSearchCV + TimeSeriesSplit (4 folds) on train;
    each model's threshold chosen from out-of-fold train predictions.

    ## Chosen model: **{CHOSEN}**

    ## 1. Train cross-validation (used for the choice)
    {md(cv_table, ["threshold", "accuracy", "recall", "precision", "f1", "FN", "FP"])}
    ## 2. Test 2021–2025 (evaluated once, after the choice)
    {md(test_table, ["accuracy", "recall", "precision", "f1", "TP", "FN", "FP", "TN", "new_floods_caught"])}
    ## 3. Train set (fit check)
    {md(train_table, ["recall", "precision", "f1", "TP", "FN", "FP", "TN"])}
    ## 4. Tuned settings
    {chr(10).join(f"- **{k}**: {v}, threshold {thresholds[k]}" for k, v in best_params.items())}

    ![metrics](figures/model_selection_metrics.png)
    ![chosen model](figures/model_selection_confusion_matrix_chosen.png)
    """
    (REPORTS_DIR / "model_selection_report.md").write_text(report)

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", None)
    show = ["threshold", "recall", "precision", "f1", "TP", "FN", "FP", "TN"]
    print("\nTRAIN CV:"); print(cv_table[show].round(3))
    print("\nTEST:"); print(test_table[["recall", "precision", "f1", "TP", "FN", "FP", "TN", "new_floods_caught"]].round(3))
    print("\nTRAIN (fit check):"); print(train_table[["recall", "precision", "f1", "FN", "FP"]].round(3))
    print("\nBest params:", json.dumps(meta["all_best_params"], indent=1))
    return {"cv": cv_table, "train": train_table, "test": test_table, "chosen": CHOSEN, "best_ml": best_ml, "thresholds": thresholds}


if __name__ == "__main__":
    main()
