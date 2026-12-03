"""Step 4 - feature selection: versioned train/test datasets with low-correlated features (Class 4).

Team rule: every pair of kept features must have |Pearson r| < 0.5, measured on TRAIN only.

Greedy selection: walk through a priority list of features and keep a feature only if
|r| < 0.5 with every feature already kept. The versions differ only in the priority list:

  v1_strict      priority = |correlation with target| (strongest first), all 17 features
                 -> discharge_cfs, stage_change_3d, day_of_year_cos, history_incomplete
  v2_level_trend priority = domain knowledge first: the flood label is defined on the river
                 LEVEL (stage_ft >= 42 ft) and the 1-day change says if it is rising; then
                 the rest by |r with target|. history_incomplete is excluded because it is 0
                 on every flood day in train (the model would learn a false "patched = safe" rule).

Each version is compared with TimeSeriesSplit cross-validation on TRAIN only
(the test part is not used to choose the version).

Input : data/clean/{train,test}_clean.csv
Output: data/features/<version>/{train,test}.csv
        reports/feature_selection.json   (kept/dropped per version + CV comparison)

Run from the project folder:
    PYTHONPATH=src .venv/bin/python -m flood_prediction.feature_selection
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from flood_prediction.cleaning import CLEAN_DIR, INFO_COLUMNS, MISSING_FLAG, MODEL_FEATURES
from flood_prediction.config import FEATURES_DIR, FINAL_VERSION, REPORTS_DIR, SEED, TARGET

MAX_ABS_CORR = 0.5
OUT_DIR = FEATURES_DIR
REPORT = REPORTS_DIR / "feature_selection.json"
RECOMMENDED = FINAL_VERSION

VERSIONS = {
    "v1_strict": {"must_try_first": [], "exclude": [],
                  "idea": "strict rule only; priority by correlation with target"},
    "v2_level_trend": {"must_try_first": ["stage_ft", "stage_change_1d"], "exclude": [MISSING_FLAG],
                       "force_include": ["day_of_year_sin"],
                       "idea": "same |r|<0.5 rule; river level + 1-day trend first; no history flag; "
                               "day_of_year_sin added on team request so the season has both sin and cos"},
    "v3_relaxed_079": {"must_try_first": ["stage_ft", "stage_change_1d"], "exclude": [MISSING_FLAG],
                       "limit": 0.79, "inclusive": True,
                       "idea": "relaxed rule |r| <= 0.79 so Logistic Regression gets more features; "
                               "same priority as v2 (level + 1-day trend first), no history flag"},
}
# Team decision: day_of_year_sin is kept in v2 even though |r| with stage_ft is 0.504 on train
# (just over 0.5). sin and cos together encode the calendar day; one alone is ambiguous.


def select_version(train, spec):
    """Greedy selection, then add any team-approved exceptions. Returns (kept, dropped, exceptions)."""
    limit, inclusive = spec.get("limit", MAX_ABS_CORR), spec.get("inclusive", False)
    kept, dropped, _ = select_low_correlation(train, spec["must_try_first"], spec["exclude"], limit, inclusive)
    corr = train[MODEL_FEATURES].corr().abs()
    exceptions = {}
    for f in spec.get("force_include", []):
        if f not in kept:
            kept.append(f)
            dropped.pop(f, None)
            exceptions[f] = {k: round(float(corr.loc[f, k]), 3) for k in kept
                             if k != f and corr.loc[f, k] >= limit}
    return kept, dropped, exceptions


def select_low_correlation(train, must_try_first=(), exclude=(), limit=MAX_ABS_CORR, inclusive=False):
    """Greedy selection on TRAIN data. Returns (kept, dropped, target_strength).
    inclusive=False keeps a feature if |r| < limit with every kept one; inclusive=True if |r| <= limit."""
    candidates = [f for f in MODEL_FEATURES if f not in exclude]
    corr = train[candidates].corr().abs()
    strength = train[candidates].corrwith(train[TARGET]).abs().sort_values(ascending=False)
    order = list(must_try_first) + [f for f in strength.index if f not in must_try_first]
    kept, dropped = [], {}
    for feature in order:
        blockers = [k for k in kept if (corr.loc[feature, k] > limit if inclusive else corr.loc[feature, k] >= limit)]
        if blockers:
            worst = max(blockers, key=lambda k: corr.loc[feature, k])
            dropped[feature] = {"too_similar_to": worst, "abs_r": round(float(corr.loc[feature, worst]), 3)}
        else:
            kept.append(feature)
    for f in exclude:
        dropped[f] = {"too_similar_to": None, "abs_r": None, "reason": "excluded by design"}
    return kept, dropped, strength


def cv_scores(train, features):
    """Time-ordered cross-validation on TRAIN only (4 expanding windows)."""
    cv = TimeSeriesSplit(n_splits=4, gap=1)
    models = {
        "logistic_regression": Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(
            max_iter=3000, class_weight="balanced", random_state=SEED))]),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                class_weight="balanced", n_jobs=-1, random_state=SEED),
    }
    out = {}
    for name, model in models.items():
        r = cross_validate(model, train[features], train[TARGET], cv=cv, scoring=["recall", "precision", "f1"])
        out[name] = {m: round(float(np.mean(r[f"test_{m}"])), 3) for m in ("recall", "precision", "f1")}
    return out


def main():
    train = pd.read_csv(CLEAN_DIR / "train_clean.csv")
    test = pd.read_csv(CLEAN_DIR / "test_clean.csv")
    report = {"rule": f"every pair of kept features has |Pearson r| < {MAX_ABS_CORR} on train",
              "recommended_version": RECOMMENDED, "versions": {}}

    for version, spec in VERSIONS.items():
        kept, dropped, exceptions = select_version(train, spec)
        folder = OUT_DIR / version
        folder.mkdir(parents=True, exist_ok=True)
        for name, d in [("train", train), ("test", test)]:
            d[INFO_COLUMNS + kept + [TARGET]].to_csv(folder / f"{name}.csv", index=False)
        pair = train[kept].corr().abs().where(lambda m: m < 1)
        report["versions"][version] = {
            "idea": spec["idea"],
            "rule": f"|r| {'<=' if spec.get('inclusive') else '<'} {spec.get('limit', MAX_ABS_CORR)}",
            "max_abs_corr": spec.get("limit", MAX_ABS_CORR), "inclusive": spec.get("inclusive", False),
            "kept_features": kept,
            "dropped_features": dropped,
            "team_exceptions_to_rule": exceptions,
            "max_abs_pair_corr_kept": round(float(pair.max().max()), 3),
            "files": [f"data/features/{version}/{n}.csv" for n in ("train", "test")],
            "cv_on_train": cv_scores(train, kept),
        }

    report["reference_all_17_features"] = {"files": ["data/clean/train_clean.csv", "data/clean/test_clean.csv"],
                                           "cv_on_train": cv_scores(train, MODEL_FEATURES)}
    report["rows"] = {"train": len(train), "test": len(test)}
    REPORT.write_text(json.dumps(report, indent=2))

    for version, v in report["versions"].items():
        print(f"{version:15s} kept={v['kept_features']}  max|r|={v['max_abs_pair_corr_kept']}")
    rows = {k: v["cv_on_train"] for k, v in report["versions"].items()}
    rows["all_17 (reference)"] = report["reference_all_17_features"]["cv_on_train"]
    table = pd.DataFrame({(k, m): s for k, models in rows.items() for m, s in models.items()}).T
    print("\nCross-validation on train (mean of 4 time-ordered folds):"); print(table.to_string())
    return report


if __name__ == "__main__":
    main()
