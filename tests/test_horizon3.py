"""Checks for the 3-day-ahead dataset and model."""
import json

import pandas as pd
import pytest

from flood_prediction.config import FEATURES, MODELS_DIR, PROCESSED_DIR
from flood_prediction.horizon3 import HORIZON, OUT_DATA, TARGET3

pytestmark = pytest.mark.skipif(not (OUT_DATA / "train.csv").exists(), reason="run flood_prediction.horizon3 first")


def load(name):
    return pd.read_csv(OUT_DATA / f"{name}.csv", parse_dates=["date"])


def test_label_is_the_river_level_three_days_later():
    daily = pd.read_csv(PROCESSED_DIR / "daily_observations.csv", parse_dates=["date"]).set_index("date").stage_ft
    for name in ("train", "test"):
        d = load(name).sample(300, random_state=0)
        later = daily.reindex(d.date + pd.Timedelta(days=HORIZON)).to_numpy()
        assert ((later >= 42).astype(int) == d[TARGET3].to_numpy()).all()


def test_split_is_chronological_and_purged():
    train, test = load("train"), load("test")
    assert train.date.max() + pd.Timedelta(days=HORIZON) < test.date.min()   # no train label in the test years
    assert set(train[TARGET3]) == set(test[TARGET3]) == {0, 1}


def test_no_future_columns_and_no_missing_values():
    for name in ("train", "test"):
        d = load(name)
        assert not {"target_date", "stage_next_day_ft", "flood_stage_next_day"} & set(d.columns)
        assert d[FEATURES + [TARGET3]].notna().all().all()


def test_saved_model_metadata():
    meta = json.loads((MODELS_DIR / "flood_model_3day_metadata.json").read_text())
    assert meta["horizon_days"] == 3 and (MODELS_DIR / "flood_model_3day.joblib").exists()
    assert meta["cv_train"]["recall"] >= 0.90


def test_final_3day_comparison_includes_linear_trend_and_follows_the_rule():
    from flood_prediction.compare_3day import BASELINE, CANDIDATES, MARGIN, MIN_RECALL, MODELS, RULES
    from flood_prediction.config import REPORTS_DIR
    assert len(MODELS) == 3 and BASELINE in MODELS and "Linear trend rule" in RULES
    assert set(pd.read_csv(REPORTS_DIR / "compare_3day/test_metrics.csv").model) == set(CANDIDATES)
    cv = pd.read_csv(REPORTS_DIR / "compare_3day/cv_train_metrics.csv", index_col=0)
    meta = json.loads((MODELS_DIR / "flood_model_3day_metadata.json").read_text())
    base = cv.loc[BASELINE, "f1"]
    winners = cv[(cv.index != BASELINE) & (cv.recall >= MIN_RECALL) & (cv.f1 > base + MARGIN)]
    assert meta["model"] == (winners.f1.idxmax() if len(winners) else BASELINE)
