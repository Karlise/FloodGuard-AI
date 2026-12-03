"""Step 7 - Logistic Regression on more features (v3: every feature pair |r| <= 0.79), aiming for recall = 1.

Same fair procedure as model_selection (everything decided on TRAIN only):
  1. Tune C with GridSearchCV + TimeSeriesSplit (score = average precision).
  2. Out-of-fold probabilities on train -> choose the HIGHEST threshold that still gives recall = 1.0
     (catch every flood day with as few false alarms as possible).
  3. Fit on all train, evaluate once on train and test, compare with the current API model (v2).
Outputs: models/logreg_v3.joblib (+ metadata), reports/logreg_v3/metrics.csv,
         reports/figures/logreg_v3_vs_current_confusion_matrices.png, reports/figures/logreg_v3_metrics.png
Run:  PYTHONPATH=src .venv/bin/python -m flood_prediction.logistic_v3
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from flood_prediction.plots import metrics_bars
from flood_prediction.config import FEATURES_DIR, FIGURES_DIR, FINAL_FEATURES, FINAL_DIR, MODELS_DIR, REPORTS_DIR, SEED, TARGET

VERSION = "v3_relaxed_079"
DATA_DIR = FEATURES_DIR / VERSION
OUT_DIR = REPORTS_DIR / "logreg_v3"
THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)
TARGET_RECALL = 1.0


def scores(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, p), "recall": recall_score(y, p, zero_division=0),
            "precision": precision_score(y, p, zero_division=0),
            "f1": f1_score(y, p, zero_division=0), "TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn)}


def draw_cm(ax, r, title):
    ink, muted = "#0b0b0b", "#52514e"
    seq = LinearSegmentedColormap.from_list("seq", ["#f0efec", "#9ec5f4", "#2a78d6", "#104281"])
    cm = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]])
    ax.imshow(np.log1p(cm), cmap=seq, vmin=0, vmax=np.log1p(cm.sum()))
    lab = [["TN", "FP\nfalse alarm"], ["FN\nmissed flood", "TP\ncaught flood"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{lab[i][j]}", ha="center", va="center", fontsize=10,
                    color="#ffffff" if np.log1p(cm[i, j]) > np.log1p(cm.sum()) * 0.6 else ink)
    ax.set_xticks([0, 1], ["No flood", "Flood"]); ax.set_yticks([0, 1], ["No flood", "Flood"])
    ax.set_xlabel("Predicted", color=muted); ax.set_ylabel("Actual", color=muted)
    ax.set_title(f"{title}\nrecall {r['recall']:.2f} · precision {r['precision']:.2f} · F1 {r['f1']:.2f}",
                 loc="left", fontsize=9.5, color=ink)
    for s in ax.spines.values(): s.set_visible(False)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True); FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(DATA_DIR / "train.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    test = pd.read_csv(DATA_DIR / "test.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    features = [c for c in train.columns if c not in ("date", "flood_stage_today", "quality_flag", TARGET)]
    X_tr, y_tr, X_te, y_te = train[features], train[TARGET], test[features], test[TARGET]
    cv = TimeSeriesSplit(n_splits=4, gap=1)

    # 1. tune C (threshold-free score)
    pipe = Pipeline([("scale", StandardScaler()),
                     ("model", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=SEED))])
    search = GridSearchCV(pipe, {"model__C": [0.01, 0.1, 1, 10, 100]}, scoring="average_precision", cv=cv,
                          n_jobs=-1).fit(X_tr, y_tr)

    # 2. out-of-fold probabilities -> highest threshold with recall = 1 on train CV
    ys, ps = [], []
    for a, b in cv.split(X_tr):
        m = clone(search.best_estimator_).fit(X_tr.iloc[a], y_tr.iloc[a])
        ys.append(y_tr.iloc[b].to_numpy()); ps.append(m.predict_proba(X_tr.iloc[b])[:, 1])
    y_oof, p_oof = np.concatenate(ys), np.concatenate(ps)
    curve = pd.DataFrame([{"threshold": t, **scores(y_oof, (p_oof >= t).astype(int))} for t in THRESHOLDS])
    full = curve[curve.recall >= TARGET_RECALL]
    if len(full):
        threshold, rule = float(full.threshold.max()), "highest threshold with out-of-fold train recall = 1.0"
    else:   # no threshold reaches recall 1 in CV -> keep the best recall, then the best F1
        threshold = float(curve.sort_values(["recall", "f1"]).iloc[-1].threshold)
        rule = (f"no threshold reached recall 1.0 in train CV (best {curve.recall.max():.3f}); "
                "chose the best recall, then the best F1")
    curve.round(4).to_csv(OUT_DIR / "threshold_curve_train_cv.csv", index=False)
    cv_row = scores(y_oof, (p_oof >= threshold).astype(int))

    # 3. fit on all train, evaluate once
    model = search.best_estimator_.fit(X_tr, y_tr)
    new_train = scores(y_tr, (model.predict_proba(X_tr)[:, 1] >= threshold).astype(int))
    new_test = scores(y_te, (model.predict_proba(X_te)[:, 1] >= threshold).astype(int))

    # current API model (v2, 4 features, threshold from model selection)
    cur_meta = json.loads((MODELS_DIR / "flood_model_metadata.json").read_text())
    cur = joblib.load(MODELS_DIR / "flood_model.joblib")
    v2_tr, v2_te = pd.read_csv(FINAL_DIR / "train.csv"), pd.read_csv(FINAL_DIR / "test.csv")
    thr_cur = cur_meta["decision_threshold"]
    cur_train = scores(v2_tr[TARGET], (cur.predict_proba(v2_tr[FINAL_FEATURES])[:, 1] >= thr_cur).astype(int))
    cur_test = scores(v2_te[TARGET], (cur.predict_proba(v2_te[FINAL_FEATURES])[:, 1] >= thr_cur).astype(int))

    table = pd.DataFrame({
        ("current v2 (4 features)", "train"): cur_train, ("current v2 (4 features)", "test"): cur_test,
        ("new v3 (5 features)", "train CV"): cv_row,
        ("new v3 (5 features)", "train"): new_train, ("new v3 (5 features)", "test"): new_test}).T
    table.round(4).to_csv(OUT_DIR / "metrics.csv")

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    draw_cm(axes[0, 0], cur_train, f"CURRENT v2 (4 features, thr {thr_cur}) - TRAIN")
    draw_cm(axes[0, 1], cur_test, f"CURRENT v2 (4 features, thr {thr_cur}) - TEST")
    draw_cm(axes[1, 0], new_train, f"NEW v3 (5 features, thr {threshold}) - TRAIN")
    draw_cm(axes[1, 1], new_test, f"NEW v3 (5 features, thr {threshold}) - TEST")
    fig.suptitle("Logistic Regression: current 4 features vs relaxed |r| <= 0.79 (5 features)",
                 x=0.01, ha="left", fontsize=12)
    plt.tight_layout(); fig.savefig(FIGURES_DIR / "logreg_v3_vs_current_confusion_matrices.png", dpi=150); plt.close(fig)

    names = ["current v2 (4 features)", "new v3 (5 features)"]
    metrics_bars([("Train set", pd.DataFrame([cur_train, new_train], index=names)),
                  ("Test 2021–2025", pd.DataFrame([cur_test, new_test], index=names))],
                 FIGURES_DIR / "logreg_v3_metrics.png",
                 "Logistic Regression: 4 features (|r| < 0.5) vs 5 features (|r| <= 0.79)", chosen=names[0])
    coef = dict(zip(features, model.named_steps["model"].coef_[0].round(4)))
    joblib.dump(model, MODELS_DIR / "logreg_v3.joblib")
    (MODELS_DIR / "logreg_v3_metadata.json").write_text(json.dumps({
        "model_name": "Logistic Regression v3 (|r| <= 0.79)", "features": features,
        "C": search.best_params_["model__C"], "decision_threshold": threshold,
        "threshold_rule": rule,
        "coefficients_on_scaled_features": {k: float(v) for k, v in coef.items()},
        "cv_train": cv_row, "train": new_train, "test": new_test}, indent=2))

    pd.set_option("display.width", 200); pd.set_option("display.max_columns", None)
    print("features:", features, "| best C:", search.best_params_["model__C"], "| threshold:", threshold)
    print("threshold rule:", rule)
    print(table[["accuracy", "recall", "precision", "f1", "TP", "FN", "FP", "TN"]].round(3))
    print("coefficients:", coef)
    return {"table": table, "threshold": threshold, "rule": rule, "features": features,
            "C": search.best_params_["model__C"]}


if __name__ == "__main__":
    main()
