"""Tests for the FloodGuard-AI API. Run: .venv/bin/python -m pytest tests/test_api.py -q"""
from datetime import date, timedelta

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api.app as api
from flood_prediction.data import make_features

FIXED_TODAY = date(2026, 12, 3)
LEVELS = [18.53, 19.48, 20.93, 24.48, 27.32, 28.66, 31.04, 36.81]       # real readings, 22 Feb - 1 Mar 2021
FLOWS = [312000, 426000]                                                  # last 2 days of the March 2021 rise
HIGH_FLOWS = [359000, 435000]
NORMAL_FLOWS = [19500, 14800]
HIGH_LEVELS = [35.93, 37.67, 38.35, 37.89, 36.16, 33.32, 32.47, 37.26]   # Feb 2025, before the flood
NORMAL_LEVELS = [11.44, 11.27, 11.11, 11.74, 11.77, 11.43, 11.22, 11.02]  # July 2024


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "today", lambda: FIXED_TODAY)   # make "today" fixed for the tests
    with TestClient(api.app) as c:
        yield c


def body(**kw):
    return {"forecast_date": str(FIXED_TODAY + timedelta(days=3)), "levels_ft": LEVELS, "flows_cfs": FLOWS, **kw}


def errors(r):
    assert r.status_code == 422, r.text
    return " | ".join(d["message"] for d in r.json()["details"])


# ---------------- normal use ----------------
def test_health_and_model_info(client):
    h = client.get("/health").json()
    assert h["model_loaded"] is True and h["status"] == "ok"
    info = client.get("/model-info").json()
    assert info["name"] == "FloodGuard-AI" and info["horizon_days"] == 3 and info["main_metric"] == "F2"
    assert {"f2", "recall", "precision", "f1", "accuracy"} <= set(info["test"])
    assert info["input_rules"]["levels_ft"]["count"] == 8 and info["input_rules"]["flows_cfs"]["count"] == 2
    assert info["features"] == ["stage_ft", "stage_change_1d", "day_of_year_sin", "day_of_year_cos", "stage_lag_7d",
                                "discharge_growth_1d"]


def test_high_water_gives_high_risk_with_reasons(client):
    out = client.post("/predict", json=body(levels_ft=HIGH_LEVELS, flows_cfs=HIGH_FLOWS)).json()
    assert out["high_risk"] is True and out["flood_risk"] == "HIGH RISK OF FLOOD" and out["risk_band"] == "high"
    assert out["readings_to"] == "2026-12-03" and out["readings_from"] == "2026-11-26"
    assert out["change_last_day_ft"] == pytest.approx(4.79) and out["trend_projection_ft"] == pytest.approx(51.63)
    assert out["drivers"][0]["effect"] == "raises risk" and len(out["drivers"]) == 3
    assert out["warnings"] == [] and out["flooding_now"] is False


def test_river_already_above_flood_stage_always_warns(client):
    """The user's case: 44 ft and flat in December. The model alone is just under its line, the safety rule warns."""
    out = client.post("/predict", json=body(levels_ft=[40, 42, 45, 50, 49, 45, 44, 44],
                                            flows_cfs=[480000, 470000])).json()
    assert out["probability"] < out["decision_threshold"]
    assert out["flooding_now"] is True and out["high_risk"] is True and out["risk_band"] == "flooding"
    assert out["flood_risk"] == "HIGH RISK OF FLOOD"


def test_rising_river_in_december_is_elevated_not_a_warning(client):
    """The March 2021 rise scores just under the 0.92 threshold in December (the model knows floods peak Feb-Apr)."""
    out = client.post("/predict", json=body()).json()
    assert out["risk_band"] == "elevated" and out["high_risk"] is False and 0.5 <= out["probability"] < 0.92


def test_normal_river_is_no_high_risk(client):
    out = client.post("/predict", json=body(levels_ft=NORMAL_LEVELS, flows_cfs=NORMAL_FLOWS)).json()
    assert out["high_risk"] is False and out["risk_band"] == "low" and out["probability"] < 0.01


def test_features_match_the_training_code():
    """The API's own formulas must give exactly what data.make_features gave in training."""
    idx = pd.date_range("2021-02-22", periods=8, name="date")
    daily = pd.DataFrame({"stage_ft": LEVELS, "discharge_cfs": [150000.0] * 6 + FLOWS}, index=idx)
    expected = make_features(daily).iloc[-1][api.FEATURES]
    got = api.features_from_readings(LEVELS, FLOWS, idx[-1].date())
    assert pd.Series(got)[api.FEATURES].to_numpy() == pytest.approx(expected.to_numpy().astype(float))


def test_prediction_matches_saved_model_on_a_real_test_day(client, monkeypatch):
    daily = pd.read_csv(api.HERE.parent / "data/processed/daily_observations.csv", parse_dates=["date"]).set_index("date")
    test = pd.read_csv(api.HERE.parent / "data/features/test.csv", parse_dates=["date"])
    row = test.iloc[60]                                    # a winter day in 2021
    w = daily.loc[row.date - pd.Timedelta(days=7):row.date]
    monkeypatch.setattr(api, "today", lambda: row.date.date())               # readings end "today"
    r = client.post("/predict", json={"forecast_date": str((row.date + pd.Timedelta(days=3)).date()),
                                      "levels_ft": w.stage_ft.tolist(), "flows_cfs": w.discharge_cfs.iloc[-2:].tolist()})
    expected = joblib.load(api.MODEL_FILE).predict_proba(test.loc[[60], api.FEATURES])[0, 1]
    assert r.status_code == 200 and r.json()["probability"] == pytest.approx(expected, abs=1e-4)


# ---------------- dates ----------------
def test_forecast_is_always_three_days_after_today(client):
    out = client.post("/predict", json=body()).json()
    assert out["forecast_date"] == "2026-12-06" and out["readings_to"] == str(FIXED_TODAY)    # readings end today


@pytest.mark.parametrize("value, words", [
    ("2026-12-02", "in the past"), ("2026-12-03", "must be 2026-12-06"), ("2026-12-04", "must be 2026-12-06"),
    ("2026-12-07", "must be 2026-12-06"), ("2026-02-30", "real date"),
    ("03/12/2026", "YYYY-MM-DD"), ("tomorrow", "YYYY-MM-DD"), (20261204, "YYYY-MM-DD"), (None, "YYYY-MM-DD")])
def test_bad_dates_are_rejected_with_a_clear_message(client, value, words):
    assert words in errors(client.post("/predict", json=body(forecast_date=value)))


# ---------------- wrong values ----------------
def replace(values, i, v):
    out = list(values); out[i] = v
    return out


@pytest.mark.parametrize("levels, words", [
    (replace(LEVELS, 3, "abc"), "must be a number"),               # letters
    (replace(LEVELS, 3, "24.5"), "must be a number"),              # number sent as text
    (replace(LEVELS, 3, True), "must be a number"),                # true/false
    (replace(LEVELS, 3, None), "must be a number"),                # empty
    (replace(LEVELS, 0, -2.0), "between 0 and 80 ft"),             # negative
    (replace(LEVELS, 7, 95.0), "between 0 and 80 ft"),             # impossible height
    (replace(LEVELS, 7, 426000), "looks like a river flow"),       # flow typed in the level box
    (replace(LEVELS, 7, 55.0), "in one day"),                      # +24 ft in one day
    (LEVELS[:7], "need exactly 8 values"),                         # a day missing
    (LEVELS + [30.0], "need exactly 8 values"),                    # a day too many
])
def test_bad_levels_are_rejected(client, levels, words):
    assert words in errors(client.post("/predict", json=body(levels_ft=levels)))


@pytest.mark.parametrize("flows, words", [
    (["lots", 426000], "must be a number"),
    ([312000, 426.0], "Did you type it in thousands"),        # 426 instead of 426,000
    ([312000, 0.0], "between 1,000 and 2,000,000"),
    ([312000, 5e6], "between 1,000 and 2,000,000"),
    ([426000], "need exactly 2 values"),
])
def test_bad_flows_are_rejected(client, flows, words):
    assert words in errors(client.post("/predict", json=body(flows_cfs=flows)))


def test_high_level_with_tiny_flow_is_rejected(client):
    assert "does not match" in errors(client.post("/predict", json=body(flows_cfs=[312000, 30000.0])))


def test_non_finite_extra_fields_and_bad_json_are_rejected(client):
    assert "is not an accepted field" in errors(client.post("/predict", json={**body(), "rain_mm": 3}))
    assert "missing" in errors(client.post("/predict", json={"forecast_date": "2026-12-04"}))
    r = client.post("/predict", content="{not json", headers={"content-type": "application/json"})
    assert "not valid JSON" in errors(r)
    r = client.post("/predict", content='{"forecast_date": "2026-12-04", "levels_ft": [NaN, 1, 1, 1, 1, 1, 1, 1], '
                                        '"flows_cfs": [2e5, 2e5]}',
                    headers={"content-type": "application/json"})
    assert r.status_code == 422


# ---------------- unusual but possible values ----------------
def test_unusual_values_are_accepted_with_a_warning(client):
    out = client.post("/predict", json=body(levels_ft=replace(LEVELS, 0, 8.0))).json()
    assert any("outside the range seen in training" in w for w in out["warnings"])
    out = client.post("/predict", json=body(levels_ft=[20.0] * 8)).json()
    assert any("identical" in w for w in out["warnings"])
    big_jump = [18.0, 18.0, 18.0, 18.0, 18.0, 18.0, 18.0, 30.0]           # +12 ft: possible, never seen
    out = client.post("/predict", json=body(levels_ft=big_jump)).json()
    assert any("larger than any seen" in w for w in out["warnings"])


def test_model_unavailable_returns_503(client, monkeypatch):
    monkeypatch.setitem(api.state, "model", None)
    assert client.post("/predict", json=body()).status_code == 503
    assert client.get("/health").json()["status"] == "unavailable"


def test_ui_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "FloodGuard-AI" in r.text and "Check flood risk" in r.text
    assert "/predict" in r.text and "predict-3day" not in r.text and "Next-day" not in r.text
