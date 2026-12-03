"""Tests for the flood risk API. Run: .venv/bin/python -m pytest tests/test_api.py -q"""
from datetime import date, timedelta

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api.app as api

FIXED_TODAY = date(2026, 12, 2)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "today", lambda: FIXED_TODAY)   # make "today" fixed for the tests
    with TestClient(api.app) as c:
        yield c


def body(**kw):
    """Two days of river levels -> flood risk for forecast_date."""
    return {"forecast_date": str(FIXED_TODAY + timedelta(days=1)),
            "level_2_days_before_ft": 40.1, "level_1_day_before_ft": 41.2, **kw}


def test_health_and_model_info(client):
    assert client.get("/health").json()["model_loaded"] is True
    info = client.get("/model-info").json()
    assert info["decision_threshold"] == 0.85 and "HIGH RISK OF FLOOD" in info["output_labels"]
    assert set(info["inputs"]) == {"forecast_date", "level_2_days_before_ft", "level_1_day_before_ft"}


def test_two_levels_become_level_and_change_features(client):
    out = client.post("/predict", json=body(level_2_days_before_ft=40.0, level_1_day_before_ft=41.5)).json()
    assert out["features_used"]["stage_ft"] == 41.5
    assert out["features_used"]["stage_change_1d"] == pytest.approx(1.5)
    assert out["levels_used"] == {"2026-12-01": 40.0, "2026-12-02": 41.5}   # dates of the two readings


def test_high_risk_when_river_near_flood_stage_and_rising_in_flood_season(client):
    r = client.post("/predict", json=body(forecast_date="2027-03-11",
                                          level_2_days_before_ft=40.0, level_1_day_before_ft=41.5))
    assert r.status_code == 200
    out = r.json()
    assert out["flood_risk"] == "HIGH RISK OF FLOOD" and out["high_risk"] is True
    assert out["probability"] >= out["decision_threshold"]
    assert out["observation_date"] == "2027-03-10"


def test_disagreement_with_trend_rule_is_in_rule_check_only(client):
    """Model leans on season: a rising river near 42 ft in December can score below the threshold.
    The disagreement is reported in rule_check, not as a warning (removed on team request)."""
    out = client.post("/predict", json=body(level_2_days_before_ft=40.0, level_1_day_before_ft=41.5)).json()
    if not out["high_risk"]:
        assert out["rule_check"]["above_flood_stage"] is True and out["rule_check"]["agrees_with_model"] is False
    assert not any("disagree" in w for w in out["warnings"])


def test_no_high_risk_for_normal_river(client):
    out = client.post("/predict", json=body(level_2_days_before_ft=15.3, level_1_day_before_ft=15.0)).json()
    assert out["flood_risk"] == "NO HIGH RISK OF FLOOD" and out["high_risk"] is False
    assert out["rule_check"]["agrees_with_model"] is True


def test_today_is_allowed_but_past_date_is_rejected(client):
    assert client.post("/predict", json=body(forecast_date=str(FIXED_TODAY))).status_code == 200
    r = client.post("/predict", json=body(forecast_date=str(FIXED_TODAY - timedelta(days=1))))
    assert r.status_code == 422
    assert r.json()["details"][0]["field"] == "forecast_date"
    assert "in the past" in r.json()["details"][0]["message"]


def test_future_dates_allowed_with_warning_and_far_future_rejected(client):
    r = client.post("/predict", json=body(forecast_date=str(FIXED_TODAY + timedelta(days=10))))
    assert r.status_code == 200 and any("more than one day ahead" in w for w in r.json()["warnings"])
    far = client.post("/predict", json=body(forecast_date=str(FIXED_TODAY + timedelta(days=400))))
    assert far.status_code == 422


@pytest.mark.parametrize("bad", [
    {"level_1_day_before_ft": -5}, {"level_2_days_before_ft": 120}, {"level_1_day_before_ft": "high"},
    {"forecast_date": "02/12/2026"}, {"extra_field": 1}, {"stage_ft": 41.2},           # old field name
    {"level_2_days_before_ft": 10.0, "level_1_day_before_ft": 45.0},                  # 35 ft jump in a day
])
def test_invalid_inputs_are_rejected(client, bad):
    assert client.post("/predict", json=body(**bad)).status_code == 422


def test_missing_field_is_rejected(client):
    data = body(); del data["level_2_days_before_ft"]
    r = client.post("/predict", json=data)
    assert r.status_code == 422 and r.json()["details"][0]["field"] == "level_2_days_before_ft"


def test_out_of_training_range_gives_warning(client):
    r = client.post("/predict", json=body(level_2_days_before_ft=59.5, level_1_day_before_ft=60.0))
    assert r.status_code == 200 and any("training range" in w for w in r.json()["warnings"])


def test_api_matches_saved_model_and_training_season_formula(client):
    """Two levels from the real data must give the same probability as the saved model on that row."""
    test = pd.read_csv(api.HERE.parent / "data/features/v2_level_trend/test.csv", parse_dates=["date"])
    row = test.iloc[100]
    cos_, sin_ = api.season_features(row.date.date())
    assert cos_ == pytest.approx(row.day_of_year_cos) and sin_ == pytest.approx(row.day_of_year_sin)
    expected = joblib.load(api.MODEL_FILE).predict_proba(test.loc[[100], api.FEATURES])[0, 1]
    r = client.post("/predict", json=body(level_2_days_before_ft=float(row.stage_ft - row.stage_change_1d),
                                          level_1_day_before_ft=float(row.stage_ft),
                                          forecast_date=str(date(2027, row.date.month, row.date.day)
                                                            + timedelta(days=1))))
    # 2027 and 2021 are both non-leap years -> same day of year -> same probability
    assert r.status_code == 200
    assert r.json()["probability"] == pytest.approx(expected, abs=1e-4)


def test_model_unavailable_returns_503(client, monkeypatch):
    monkeypatch.setitem(api.state, "model", None)
    assert client.post("/predict", json=body()).status_code == 503
    assert client.get("/health").json()["status"] == "unavailable"


def test_ui_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Check flood risk" in r.text and "level_2_days_before_ft" in r.text
    assert "/predict-3day" in r.text and "3-day forecast" in r.text


# ---------------- 3-day forecast ----------------
LEVELS = [18.53, 19.48, 20.93, 24.48, 27.32, 28.66, 31.04, 36.81]
FLOWS = [171000, 198000, 251000, 286000, 295000, 312000, 426000]


def body3(**kw):
    return {"forecast_date": "2027-03-04", "levels_ft": LEVELS, "flows_cfs": FLOWS, **kw}


def test_3day_features_match_training_feature_code():
    """The API's 16 features must equal flood_prediction.data.make_features for the same history."""
    from flood_prediction.data import make_features
    idx = pd.date_range("2027-02-22", periods=8, name="date")
    daily = pd.DataFrame({"stage_ft": LEVELS, "discharge_cfs": [100000] + FLOWS}, index=idx)
    expected = make_features(daily).iloc[-1][api.FEATURES3]
    got = pd.Series(api.features_3day(LEVELS, FLOWS, idx[-1].date()))[api.FEATURES3]
    pd.testing.assert_series_equal(got.astype(float), expected.astype(float), check_names=False, atol=1e-9)


def test_3day_prediction_matches_saved_model_on_real_test_row(client):
    """Real 2021-03-01 history (flood on 2021-03-04), moved to 2027 (same day of year)."""
    test = pd.read_csv(api.HERE.parent / "data/horizon3/test.csv", parse_dates=["date"])
    row = test[test.date == "2021-03-01"]
    expected = joblib.load(api.MODEL3_FILE).predict_proba(row[api.FEATURES3])[0, 1]
    out = client.post("/predict-3day", json=body3()).json()
    assert out["probability"] == pytest.approx(expected, abs=1e-4)
    assert out["flood_risk"] == "HIGH RISK OF FLOOD" and out["issue_date"] == "2027-03-01"
    assert list(out["levels_used"]) [0] == "2027-02-22" and len(out["flows_used"]) == 7


def test_3day_normal_river_is_no_high_risk(client):
    out = client.post("/predict-3day", json=body3(forecast_date="2027-07-18",
                      levels_ft=[11.44, 11.27, 11.11, 11.74, 11.77, 11.43, 11.22, 11.02],
                      flows_cfs=[28200, 20200, 37100, 33900, 28100, 19500, 14800])).json()
    assert out["flood_risk"] == "NO HIGH RISK OF FLOOD" and out["probability"] < 0.01


@pytest.mark.parametrize("bad", [
    {"forecast_date": str(FIXED_TODAY - timedelta(days=1))}, {"levels_ft": LEVELS[:7]}, {"flows_cfs": FLOWS + [1]},
    {"levels_ft": LEVELS[:7] + [95]}, {"flows_cfs": [-1] + FLOWS[1:]}, {"levels_ft": [10] * 7 + [45]},  # 35 ft jump
    {"extra": 1},
])
def test_3day_invalid_inputs_are_rejected(client, bad):
    assert client.post("/predict-3day", json=body3(**bad)).status_code == 422


def test_health_reports_both_models(client):
    h = client.get("/health").json()
    assert h["model_loaded"] and h["model_3day_loaded"]
    assert client.get("/model-info").json()["three_day_model"]["endpoint"] == "POST /predict-3day"
