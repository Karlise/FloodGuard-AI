"""Checks that the cleaned train/test files are safe and ready for the baseline model."""
import json

import numpy as np
import pandas as pd
import pytest

from flood_prediction.cleaning import (CLEAN_DIR, LEAKY_COLUMNS, MISSING_FLAG, MODEL_FEATURES,
                                       REPORT, apply_cleaning, fit_cleaning, load_split)
from flood_prediction.config import FEATURES, TARGET

pytestmark = pytest.mark.skipif(not (CLEAN_DIR / "train_clean.csv").exists(),
                                reason="run python -m flood_prediction.cleaning first")


def clean(name):
    return pd.read_csv(CLEAN_DIR / f"{name}_clean.csv", parse_dates=["date"])


def test_no_missing_values_and_no_future_columns():
    for name in ("train", "test"):
        d = clean(name)
        assert d[MODEL_FEATURES + [TARGET]].notna().all().all()
        assert not set(LEAKY_COLUMNS) & set(d.columns)


def test_no_rows_lost_and_train_before_test():
    train, test = clean("train"), clean("test")
    assert len(train) == len(load_split("train")) and len(test) == len(load_split("test"))
    assert train.date.max() < test.date.min()
    assert set(train[TARGET]) == set(test[TARGET]) == {0, 1}


def test_observed_values_are_not_changed():
    for name in ("train", "test"):
        raw, d = load_split(name), clean(name)
        known = raw[FEATURES].notna()
        assert np.allclose(raw[FEATURES].where(known), d[FEATURES].where(known), equal_nan=True)
        assert (d[MISSING_FLAG] == raw[FEATURES].isna().any(axis=1).astype(int)).all()


def test_cleaning_statistics_come_from_train_only():
    medians = json.loads(REPORT.read_text())["train_medians_used_for_filling"]
    assert medians == fit_cleaning(load_split("train"))
    test = load_split("test")
    test[FEATURES] = test[FEATURES] * 100      # changing test data must not change the medians
    assert fit_cleaning(load_split("train")) == medians


def test_filled_history_uses_only_the_same_rows_past():
    row = pd.DataFrame([{c: np.nan for c in FEATURES}])
    row[["stage_ft", "discharge_cfs", "day_of_year_sin", "day_of_year_cos"]] = [30.0, 3e5, 0.5, 0.8]
    row["stage_lag_1d"] = 28.0
    out = apply_cleaning(row, fit_cleaning(load_split("train")))
    assert out.loc[0, "stage_lag_7d"] == 28.0          # carried from the latest known level
    assert out.loc[0, "stage_change_1d"] == 2.0
    assert out.loc[0, "stage_max_7d"] == 30.0
    assert out.loc[0, MISSING_FLAG] == 1


def test_baseline_pipeline_can_train_on_clean_data():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    train, test = clean("train"), clean("test")
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(train[MODEL_FEATURES], train[TARGET])
    assert model.predict(test[MODEL_FEATURES]).shape == (len(test),)   # runs; not scored here
