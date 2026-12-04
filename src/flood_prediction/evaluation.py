"""Shared evaluation helpers: metrics (incl. F2), time-ordered CV, threshold choice, rules, lead time."""
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, fbeta_score, precision_score,
                             recall_score)
from sklearn.model_selection import TimeSeriesSplit

from flood_prediction.config import BETA, FLOOD_STAGE_FT, HORIZON

THRESHOLDS = np.round(np.arange(0.02, 0.99, 0.02), 2)
METRIC_COLS = ["accuracy", "precision", "recall", "f1", "f2"]
COUNT_COLS = ["TP", "FN", "FP", "TN"]


def cv_splitter():
    """4 expanding time windows on TRAIN; a gap of HORIZON days so no label overlaps the next fold."""
    return TimeSeriesSplit(n_splits=4, gap=HORIZON)


def scores(y, p):
    """Accuracy, precision, recall, F1, F2 and the confusion-matrix counts."""
    y, p = np.asarray(y).astype(int), np.asarray(p).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, p), "precision": precision_score(y, p, zero_division=0),
            "recall": recall_score(y, p, zero_division=0), "f1": f1_score(y, p, zero_division=0),
            "f2": fbeta_score(y, p, beta=BETA, zero_division=0),
            "TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn)}


def oof_probabilities(estimator, X, y, cv=None):
    """Out-of-fold probabilities on TRAIN: each fold is predicted by a model fitted only on earlier years."""
    cv = cv or cv_splitter()
    ys, ps = [], []
    for a, b in cv.split(X):
        m = clone(estimator).fit(X.iloc[a], y.iloc[a])
        ys.append(y.iloc[b].to_numpy()); ps.append(m.predict_proba(X.iloc[b])[:, 1])
    return np.concatenate(ys), np.concatenate(ps)


def best_threshold(y, prob):
    """Warning threshold with the highest F2 on out-of-fold TRAIN predictions (ties -> higher threshold)."""
    curve = pd.DataFrame([{"threshold": t, **scores(y, prob >= t)} for t in THRESHOLDS])
    best = curve.sort_values(["f2", "threshold"], ascending=[False, False]).iloc[0]
    return float(best.threshold), curve


def rule_predict(X, kind):
    """Rules without training. persistence: flooded today -> flooded in 3 days.
    trend: the river keeps its 1-day change for 3 more days: level + 3 x change >= 42 ft."""
    if kind == "persistence":
        return (X["stage_ft"] >= FLOOD_STAGE_FT).astype(int).to_numpy()
    return ((X["stage_ft"] + HORIZON * X["stage_change_1d"]) >= FLOOD_STAGE_FT).astype(int).to_numpy()


def cv_rule(X, y, kind, cv=None):
    """Score a rule on the same CV validation folds as the ML models."""
    cv = cv or cv_splitter()
    ys, ps = [], []
    for _, b in cv.split(X):
        ys.append(y.iloc[b].to_numpy()); ps.append(rule_predict(X.iloc[b], kind))
    return scores(np.concatenate(ys), np.concatenate(ps))


def lead_time(dates, warnings, stage_by_date):
    """For each flood event (run of days >= 42 ft) in the period: when was the first warning?
    A warning issued on day t is for day t+HORIZON."""
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    warned = set(dates[np.asarray(warnings) == 1] + pd.Timedelta(days=HORIZON))
    issue = {d + pd.Timedelta(days=HORIZON): d for d in dates[np.asarray(warnings) == 1]}
    s = stage_by_date[(stage_by_date.index >= dates.min()) & (stage_by_date.index <= dates.max() + pd.Timedelta(days=HORIZON))]
    flood = s >= FLOOD_STAGE_FT
    starts = flood[flood & ~flood.shift(1, fill_value=False)].index
    ends = flood[flood & ~flood.shift(-1, fill_value=False)].index
    rows = []
    for a, b in zip(starts, ends):
        days = pd.date_range(a, b)
        hit = [d for d in days if d in warned]
        first = min(issue[d] for d in hit) if hit else None
        rows.append({"flood_start": a.date(), "flood_end": b.date(), "flood_days": len(days),
                     "peak_ft": round(float(s[a:b].max()), 1), "flood_days_warned": len(hit),
                     "first_warning_issued": first.date() if first is not None else None,
                     "days_of_notice_before_start": (a - first).days if first is not None else None})
    return pd.DataFrame(rows)


INK, MUTED = "#0b0b0b", "#52514e"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f0efec", "#9ec5f4", "#2a78d6", "#104281"])


def draw_cm(ax, r, title):
    """One confusion matrix with readable labels; colour on a log scale because floods are rare."""
    cm = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]]).astype(int)
    ax.imshow(np.log1p(cm), cmap=SEQ, vmin=0, vmax=np.log1p(cm.sum()))
    lab = [["TN", "FP\nfalse alarm"], ["FN\nmissed flood", "TP\ncaught flood"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{lab[i][j]}", ha="center", va="center", fontsize=10,
                    color="#ffffff" if np.log1p(cm[i, j]) > np.log1p(cm.sum()) * 0.6 else INK)
    ax.set_xticks([0, 1], ["No flood", "Flood"]); ax.set_yticks([0, 1], ["No flood", "Flood"])
    ax.set_xlabel("Predicted (in 3 days)", color=MUTED); ax.set_ylabel("Actual (in 3 days)", color=MUTED)
    ax.set_title(f"{title}\nrecall {r['recall']:.2f} · precision {r['precision']:.2f} · "
                 f"F1 {r['f1']:.2f} · F2 {r['f2']:.2f}", loc="left", fontsize=9.5, color=INK)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
