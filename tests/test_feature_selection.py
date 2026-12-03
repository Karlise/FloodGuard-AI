"""Checks for the versioned low-correlation datasets (|r| < 0.5 between every kept pair)."""
import json

import pandas as pd
import pytest

from flood_prediction.cleaning import CLEAN_DIR, INFO_COLUMNS, MISSING_FLAG, MODEL_FEATURES
from flood_prediction.config import TARGET
from flood_prediction.feature_selection import (MAX_ABS_CORR, OUT_DIR, RECOMMENDED, REPORT, VERSIONS,
                                                select_version)

pytestmark = pytest.mark.skipif(not REPORT.exists() or not (OUT_DIR / RECOMMENDED / "train.csv").exists(),
                                reason="run python -m flood_prediction.feature_selection first")


def report():
    return json.loads(REPORT.read_text())


@pytest.mark.parametrize("version", list(VERSIONS))
def test_kept_features_are_weakly_correlated_on_train(version):
    """Every pair is |r| < 0.5, except pairs the team approved and documented in the report."""
    info = report()["versions"][version]
    kept, exceptions = info["kept_features"], info["team_exceptions_to_rule"]
    allowed = {frozenset((f, k)) for f, pairs in exceptions.items() for k in pairs}
    corr = pd.read_csv(OUT_DIR / version / "train.csv")[kept].corr().abs()
    for i, a in enumerate(kept):
        for b in kept[i + 1:]:
            if frozenset((a, b)) not in allowed:
                limit = info["max_abs_corr"]
                ok = corr.loc[a, b] <= limit if info["inclusive"] else corr.loc[a, b] < limit
                assert ok, (version, a, b)


def test_v2_keeps_both_season_features():
    kept = report()["versions"]["v2_level_trend"]["kept_features"]
    assert {"day_of_year_sin", "day_of_year_cos"} <= set(kept)


@pytest.mark.parametrize("version", list(VERSIONS))
def test_selection_is_reproducible_from_train_and_files_match(version):
    train = pd.read_csv(CLEAN_DIR / "train_clean.csv")
    kept, dropped, _ = select_version(train, VERSIONS[version])
    assert kept == report()["versions"][version]["kept_features"]
    assert set(kept) | set(dropped) == set(MODEL_FEATURES)
    for name in ("train", "test"):
        part = pd.read_csv(OUT_DIR / version / f"{name}.csv")
        full = pd.read_csv(CLEAN_DIR / f"{name}_clean.csv")
        assert list(part.columns) == INFO_COLUMNS + kept + [TARGET]
        assert len(part) == len(full) and part[kept + [TARGET]].notna().all().all()
        assert (part[kept].values == full[kept].values).all()       # values copied, not changed


def test_recommended_version_keeps_level_and_trend_without_history_flag():
    kept = report()["versions"][RECOMMENDED]["kept_features"]
    assert {"stage_ft", "stage_change_1d"} <= set(kept) and MISSING_FLAG not in kept


def test_recommended_version_beats_strict_version_in_train_cv():
    cv = {v: report()["versions"][v]["cv_on_train"] for v in VERSIONS}
    for model in ("logistic_regression", "random_forest"):
        assert cv[RECOMMENDED][model]["f1"] > cv["v1_strict"][model]["f1"]


def test_v3_relaxed_adds_features_within_079():
    info = report()["versions"]["v3_relaxed_079"]
    assert info["max_abs_corr"] == 0.79 and info["inclusive"] is True
    assert len(info["kept_features"]) > len(report()["versions"]["v2_level_trend"]["kept_features"])
    assert info["max_abs_pair_corr_kept"] <= 0.79
