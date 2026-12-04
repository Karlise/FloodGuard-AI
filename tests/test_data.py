"""Checks for steps 1-2: features from raw data, the 3-day label, and the train/test split."""
import json

import numpy as np
import pandas as pd
import pytest

from flood_prediction.config import FEATURES, RAW_FILE, SPLIT_DIR, TARGET
from flood_prediction.data import make_features, parse_raw


def history():
    idx = pd.date_range("2020-12-20", periods=30, name="date")
    return pd.DataFrame({"stage_ft": np.arange(30) + 20., "discharge_cfs": np.arange(30) * 1000. + 50000}, index=idx)


def test_features_never_use_future_values():
    before = history()
    after = before.copy()
    cutoff = pd.Timestamp("2021-01-03")
    after.loc[after.index > cutoff, ["stage_ft", "discharge_cfs"]] = 99999   # change only the future
    pd.testing.assert_frame_equal(make_features(before).loc[:cutoff, FEATURES],
                                  make_features(after).loc[:cutoff, FEATURES])


def test_label_is_the_level_three_days_later_and_missing_is_not_negative():
    daily = history()                            # level = 20, 21, 22 ... ft (42 ft on row 22)
    daily.iloc[10, daily.columns.get_loc("stage_ft")] = np.nan
    features = make_features(daily)
    assert pd.isna(features[TARGET].iloc[7])     # level on day t+3 unknown -> no label (not "no flood")
    assert features[TARGET].iloc[-3:].isna().all()
    assert features[TARGET].iloc[19] == 1        # level 3 days later = 42 ft exactly
    assert features[TARGET].iloc[18] == 0        # level 3 days later = 41 ft
    assert (features.target_date - features.index == pd.Timedelta(days=3)).all()


def test_calendar_gaps_cannot_be_silently_shifted():
    with pytest.raises(ValueError, match="calendar"):
        make_features(history().drop(history().index[10]))


def test_raw_exact_duplicates_removed_conflicts_rejected():
    payload = json.loads(RAW_FILE.read_text())
    series = payload["value"]["timeSeries"][0]["values"][0]["value"]
    series.append(dict(series[0]))
    _, audit = parse_raw(payload)
    assert audit["exact_duplicate_measurements_removed"] == 1
    series[-1]["value"] = "12345"
    with pytest.raises(ValueError, match="Conflicting"):
        parse_raw(payload)


@pytest.mark.skipif(not (SPLIT_DIR / "train.csv").exists(), reason="run the pipeline first")
def test_split_is_chronological_with_no_overlap_or_future_labels():
    train = pd.read_csv(SPLIT_DIR / "train.csv", parse_dates=["date", "target_date"])
    test = pd.read_csv(SPLIT_DIR / "test.csv", parse_dates=["date", "target_date"])
    assert train.date.max() < test.date.min()
    assert train.target_date.max() < test.date.min()          # no training label from the test period
    assert set(train[TARGET]) == set(test[TARGET]) == {0, 1}
