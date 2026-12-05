"""Checks for steps 4-6: metrics (F2), the |r| <= 0.7 feature rule and the final model decision."""
import json

import numpy as np
import pandas as pd
import pytest

from flood_prediction.config import (FEATURE_REPORT, FEATURES, FEATURES_DIR, MODEL_FILE, MODEL_META, PROCESSED_DIR,
                                     REPORTS_DIR, TARGET)
from flood_prediction.evaluation import best_threshold, lead_time, rule_predict, scores


def test_f2_weights_recall_more_than_precision():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    catches_all = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0])      # recall 1.0, precision 0.67
    cautious = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])         # recall 0.5, precision 1.0
    assert scores(y, catches_all)["f2"] > scores(y, cautious)["f2"]
    assert scores(y, catches_all)["f1"] == pytest.approx(0.8)


def test_threshold_is_chosen_by_f2():
    y = np.array([0] * 90 + [1] * 10)
    prob = np.r_[np.linspace(0, 0.5, 90), np.linspace(0.4, 1, 10)]
    thr, curve = best_threshold(y, prob)
    assert curve.loc[curve.threshold == thr, "f2"].iloc[0] == curve.f2.max()


def test_trend_rule_projects_three_days():
    X = pd.DataFrame({"stage_ft": [36.0, 40.0], "stage_change_1d": [2.0, -1.0]})
    assert rule_predict(X, "trend").tolist() == [1, 0]           # 36 + 3*2 = 42 ; 40 - 3 = 37
    assert rule_predict(X, "persistence").tolist() == [0, 0]


def test_lead_time_counts_days_of_notice():
    stage = pd.Series([30, 30, 30, 30, 43, 44, 30, 30], index=pd.date_range("2024-01-01", periods=8))
    dates = stage.index[:5]
    warnings = [0, 1, 1, 0, 0]                                   # issued Jan 2 (for Jan 5) and Jan 3 (for Jan 6)
    ev = lead_time(dates, warnings, stage)
    assert ev.iloc[0].days_of_notice_before_start == 3 and ev.iloc[0].flood_days_warned == 2


needs_pipeline = pytest.mark.skipif(not MODEL_META.exists(), reason="run the pipeline first")


@needs_pipeline
def test_kept_features_are_at_most_0_7_correlated_on_train():
    from flood_prediction.cleaning import CLEAN_DIR
    rep = json.loads(FEATURE_REPORT.read_text())
    kept = rep["chosen_features"]
    corr = pd.read_csv(CLEAN_DIR / "train_clean.csv")[kept].corr().abs().to_numpy()
    assert (corr[~np.eye(len(kept), dtype=bool)] <= 0.7).all()
    assert kept[:2] == ["stage_ft", "stage_change_1d"] and "history_incomplete" not in kept
    assert all(d["abs_r"] > 0.7 for d in rep["dropped_features"].values())
    assert len(kept) + len(rep["dropped_features"]) == len(FEATURES)


@needs_pipeline
def test_final_datasets_have_only_chosen_features_and_no_future_columns():
    feats = json.loads(FEATURE_REPORT.read_text())["chosen_features"]
    for name in ("train", "test"):
        d = pd.read_csv(FEATURES_DIR / f"{name}.csv")
        assert set(feats) <= set(d.columns) and d[feats + [TARGET]].notna().all().all()
        assert not {"target_date", "stage_in_3_days_ft"} & set(d.columns)


@needs_pipeline
def test_label_matches_the_river_three_days_later():
    daily = pd.read_csv(PROCESSED_DIR / "daily_observations.csv", parse_dates=["date"]).set_index("date").stage_ft
    for name in ("train", "test"):
        d = pd.read_csv(FEATURES_DIR / f"{name}.csv", parse_dates=["date"]).sample(300, random_state=0)
        later = daily.reindex(d.date + pd.Timedelta(days=3)).to_numpy()
        assert ((later >= 42).astype(int) == d[TARGET].to_numpy()).all()


@needs_pipeline
def test_final_model_decision_follows_the_f2_rule():
    from flood_prediction.model_selection import BASELINE, CANDIDATES, MARGIN, MODELS, RULES
    assert len(MODELS) == 3 and BASELINE in MODELS and "Linear trend rule" in RULES
    cv = pd.read_csv(REPORTS_DIR / "model_selection/cv_train_metrics.csv", index_col=0)
    assert list(cv.index) == CANDIDATES
    meta = json.loads(MODEL_META.read_text())
    winners = cv[(cv.index != BASELINE) & (cv.f2 > cv.loc[BASELINE, "f2"] + MARGIN)]
    assert meta["model"] == (winners.f2.idxmax() if len(winners) else BASELINE)
    assert meta["horizon_days"] == 3 and meta["main_metric"] == "F2" and MODEL_FILE.exists()
    assert meta["app_flooding_now_rule"]["test"]["recall"] >= meta["test"]["recall"]   # the rule can only add warnings
    assert len(meta["test_flood_events"]) >= 1


def test_no_one_day_model_is_left_in_the_project():
    from flood_prediction.config import ROOT
    for f in (ROOT / "src").rglob("*.py"):
        assert "next_day" not in f.read_text(), f
    assert not (ROOT / "models" / "flood_model.joblib").exists()
