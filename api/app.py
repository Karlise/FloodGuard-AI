"""Flood risk prediction API (Week 1 / Class 5-6), Ohio River at Cannelton (USGS 03303280).

POST /predict-3day  MAIN: flood risk 3 days ahead (final 3-day model, Logistic Regression, 16 features)
                    input: forecast_date (today or future) + the river level on the 8 days and the river
                    flow on the 7 days that end 3 days before forecast_date
POST /predict       next-day flood risk (1-day model, Logistic Regression, 4 features)
                    input: forecast_date (today or future) + the river level on the 2 days before it
Both return "HIGH RISK OF FLOOD" or "NO HIGH RISK OF FLOOD" plus the probability. The API computes
all model features itself, with the same formulas as in training.

Run from the project folder:
    .venv/bin/python -m uvicorn api.app:app --host 127.0.0.1 --port 8001
Web page: http://127.0.0.1:8001/      API docs: http://127.0.0.1:8001/docs
"""
import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Annotated
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "models"                     # written by flood_prediction.model_selection
MODEL_FILE = MODELS / "flood_model.joblib"
META = json.loads((MODELS / "flood_model_metadata.json").read_text())
FEATURES = META["features"]
THRESHOLD = float(META["decision_threshold"])
FLOOD_STAGE_FT = float(META["flood_stage_ft"])
MODEL3_FILE = MODELS / "flood_model_3day.joblib"                 # written by flood_prediction.compare_3day
META3 = json.loads((MODELS / "flood_model_3day_metadata.json").read_text())
FEATURES3 = META3["features"]
THRESHOLD3 = float(META3["decision_threshold"])
N_LEVELS, N_FLOWS = 8, 7                                         # days of history the 3-day model needs
MAX_DAYS_AHEAD = 365
TIMEZONE = os.getenv("FLOOD_API_TIMEZONE")          # e.g. "America/Chicago"; default = this computer's date
ADVICE = ("Advisory only. Based on daily mean river level at Cannelton, Indiana. "
          "Always follow official National Weather Service flood warnings.")

log = logging.getLogger("api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
state = {"model": None, "model3": None}


def today() -> date:
    """'Today' used for date validation (tests replace this function)."""
    return datetime.now(ZoneInfo(TIMEZONE)).date() if TIMEZONE else date.today()


# ---------- request / response schemas ----------
Level = Annotated[float, Field(ge=0, le=80, allow_inf_nan=False)]


def check_forecast_date(value: date) -> date:
    """forecast_date must be today or later (and within a year)."""
    now = today()
    if value < now:
        raise ValueError(f"forecast_date must be today ({now}) or a future date; {value} is in the past")
    if value > now + timedelta(days=MAX_DAYS_AHEAD):
        raise ValueError(f"forecast_date must be within {MAX_DAYS_AHEAD} days of today ({now})")
    return value


class PredictionRequest(BaseModel):
    """Two consecutive days of river levels -> flood risk for the next day (forecast_date)."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "forecast_date": str(date.today() + timedelta(days=1)),
        "level_2_days_before_ft": 40.0, "level_1_day_before_ft": 41.5}})

    forecast_date: date = Field(description="Day you want the flood risk for. Must be today or a future date.")
    level_2_days_before_ft: Level = Field(description="Mean river level (ft) two days before forecast_date")
    level_1_day_before_ft: Level = Field(description="Mean river level (ft) one day before forecast_date")

    # features the model was trained on, computed from the two levels
    @property
    def stage_ft(self) -> float:
        return self.level_1_day_before_ft

    @property
    def stage_change_1d(self) -> float:
        return round(self.level_1_day_before_ft - self.level_2_days_before_ft, 4)

    @field_validator("forecast_date")
    @classmethod
    def not_in_the_past(cls, value: date) -> date:
        return check_forecast_date(value)

    @model_validator(mode="after")
    def change_is_possible(self):
        if abs(self.stage_change_1d) > 30:
            raise ValueError("The two levels differ by more than 30 ft in one day; please check the values")
        return self


class RuleCheck(BaseModel):
    expected_level_ft: float
    above_flood_stage: bool
    agrees_with_model: bool


class PredictionResponse(BaseModel):
    forecast_date: date
    observation_date: date
    levels_used: dict[str, float]
    flood_risk: str
    high_risk: bool
    probability: float
    decision_threshold: float
    flood_stage_ft: float
    features_used: dict[str, float]
    rule_check: RuleCheck
    warnings: list[str]
    model_name: str
    model_version: str
    message: str


Flow = Annotated[float, Field(ge=0, le=2_000_000, allow_inf_nan=False)]


class Prediction3DayRequest(BaseModel):
    """River level on 8 days and flow on 7 days (oldest first) -> flood risk 3 days after the last day."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "forecast_date": "2027-03-04",
        "levels_ft": [18.53, 19.48, 20.93, 24.48, 27.32, 28.66, 31.04, 36.81],
        "flows_cfs": [171000, 198000, 251000, 286000, 295000, 312000, 426000]}})

    forecast_date: date = Field(description="Day you want the flood risk for. Must be today or a future date.")
    levels_ft: list[Level] = Field(min_length=N_LEVELS, max_length=N_LEVELS,
                                   description="Mean river level (ft) on the 8 days ending 3 days before "
                                               "forecast_date, oldest first")
    flows_cfs: list[Flow] = Field(min_length=N_FLOWS, max_length=N_FLOWS,
                                  description="Mean river flow (ft³/s) on the last 7 of those days, oldest first")

    @field_validator("forecast_date")
    @classmethod
    def not_in_the_past(cls, value: date) -> date:
        return check_forecast_date(value)

    @model_validator(mode="after")
    def changes_are_possible(self):
        jumps = [abs(b - a) for a, b in zip(self.levels_ft, self.levels_ft[1:])]
        if max(jumps) > 30:
            raise ValueError("Two consecutive levels differ by more than 30 ft in one day; please check the values")
        return self


class Prediction3DayResponse(BaseModel):
    forecast_date: date
    issue_date: date
    horizon_days: int
    flood_risk: str
    high_risk: bool
    probability: float
    decision_threshold: float
    flood_stage_ft: float
    levels_used: dict[str, float]
    flows_used: dict[str, float]
    features_used: dict[str, float]
    warnings: list[str]
    model_name: str
    message: str


def features_3day(levels: list[float], flows: list[float], issue_date: date) -> dict[str, float]:
    """The 16 training features for issue_date (= last day given). Same formulas as data.make_features."""
    s, q = levels, flows                      # s[7] = issue day, s[0] = 7 days before; q[6] = issue day
    cos_, sin_ = season_features(issue_date)
    return {
        "stage_ft": s[7], "discharge_cfs": q[6],
        "stage_lag_1d": s[6], "stage_lag_2d": s[5], "stage_lag_3d": s[4], "stage_lag_7d": s[0],
        "discharge_lag_1d": q[5],
        "stage_change_1d": s[7] - s[6], "stage_change_3d": s[7] - s[4],
        "stage_mean_3d": float(np.mean(s[5:8])), "stage_mean_7d": float(np.mean(s[1:8])),
        "stage_max_7d": float(np.max(s[1:8])),
        "discharge_mean_3d": float(np.mean(q[4:7])), "discharge_mean_7d": float(np.mean(q)),
        "day_of_year_sin": sin_, "day_of_year_cos": cos_,
    }


# ---------- app ----------
@asynccontextmanager
async def lifespan(_: FastAPI):
    for key, path, name in (("model", MODEL_FILE, META["model_name"]), ("model3", MODEL3_FILE, META3["model"])):
        try:
            state[key] = joblib.load(path)             # trusted local artifact only
            log.info("model loaded: %s (%s)", name, path.name)
        except Exception:                              # keep serving /health with status "unavailable"
            log.exception("model could not be loaded from %s", path)
            state[key] = None
    yield


app = FastAPI(title="Flood Risk Prediction API", version=META["model_version"], lifespan=lifespan,
              description="Flood risk 3 days ahead (main) and next day for the Ohio River at Cannelton "
                          "(USGS 03303280).")


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    details = [{"field": ".".join(str(p) for p in e["loc"] if p != "body") or "body",
                "message": e["msg"].removeprefix("Value error, ")} for e in exc.errors()]
    log.info("prediction request rejected: %s", [d["field"] for d in details])
    return JSONResponse(status_code=422, content={"error": "validation_error", "details": details})


def season_features(observation_date: date) -> tuple[float, float]:
    """Same formula as training: angle = 2*pi*(day_of_year - 1)/365.25 of the observation date."""
    angle = 2 * np.pi * (observation_date.timetuple().tm_yday - 1) / 365.25
    return float(np.cos(angle)), float(np.sin(angle))


@app.get("/", include_in_schema=False)
def ui():
    """Simple web page that sends the form to POST /predict and shows the result."""
    return FileResponse(HERE / "ui/index.html")


@app.get("/health")
def health():
    ok1, ok3 = state["model"] is not None, state["model3"] is not None
    return {"status": "ok" if ok1 and ok3 else "unavailable", "model_loaded": ok1, "model_3day_loaded": ok3,
            "model_version": META["model_version"], "today": str(today())}


@app.get("/model-info")
def model_info():
    return {**{k: META[k] for k in ("model_name", "model_version", "station", "trained_on", "settings",
                                    "decision_threshold", "flood_stage_ft", "training_ranges",
                                    "test_2021_2025")},
            "inputs": {"forecast_date": "today or a future date (YYYY-MM-DD)",
                       "level_2_days_before_ft": "mean river level (ft) two days before forecast_date",
                       "level_1_day_before_ft": "mean river level (ft) one day before forecast_date"},
            "features_computed_by_api": {"stage_ft": "level_1_day_before_ft",
                                         "stage_change_1d": "level_1_day_before_ft - level_2_days_before_ft",
                                         "day_of_year_cos/sin": "season of the day before forecast_date"},
            "output_labels": ["HIGH RISK OF FLOOD", "NO HIGH RISK OF FLOOD"],
            "three_day_model": {"endpoint": "POST /predict-3day", "model": META3["model"],
                                "decision_threshold": THRESHOLD3, "settings": META3["settings"],
                                "features": FEATURES3, "inputs": {
                                    "forecast_date": "today or a future date (YYYY-MM-DD)",
                                    "levels_ft": "8 daily mean levels (ft), oldest first, ending 3 days before forecast_date",
                                    "flows_cfs": "7 daily mean flows (ft³/s), oldest first, ending on the same day"},
                                "test_2021_2025": {k: META3["test"][k] for k in
                                                   ("accuracy", "precision", "recall", "f1", "TP", "FN", "FP", "TN")}}}


@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest):
    model = state["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not available")

    observation_date = req.forecast_date - timedelta(days=1)
    cos_, sin_ = season_features(observation_date)
    row = pd.DataFrame([{"stage_ft": req.stage_ft, "stage_change_1d": req.stage_change_1d,
                         "day_of_year_cos": cos_, "day_of_year_sin": sin_}])[FEATURES]
    probability = float(model.predict_proba(row)[0, 1])
    high = probability >= THRESHOLD

    expected = req.stage_ft + req.stage_change_1d
    warnings = []
    lo, hi = META["training_ranges"]["stage_ft"]
    if not lo <= req.stage_ft <= hi:
        warnings.append(f"A river level of {req.stage_ft} ft is outside the training range {lo}-{hi} ft; "
                        "the result is less reliable.")
    lo, hi = META["training_ranges"]["stage_change_1d"]
    if not lo <= req.stage_change_1d <= hi:
        warnings.append(f"A change of {req.stage_change_1d:+.2f} ft in one day is outside the training range "
                        f"{lo} to {hi} ft; the result is less reliable.")
    if req.forecast_date > today() + timedelta(days=1):
        warnings.append("The date is more than one day ahead, so the two river levels are treated as expected "
                        "levels (a what-if scenario), not measured ones.")

    log.info("prediction ok: forecast_date=%s high_risk=%s", req.forecast_date, high)
    return PredictionResponse(
        forecast_date=req.forecast_date, observation_date=observation_date,
        levels_used={str(observation_date - timedelta(days=1)): req.level_2_days_before_ft,
                     str(observation_date): req.level_1_day_before_ft},
        flood_risk="HIGH RISK OF FLOOD" if high else "NO HIGH RISK OF FLOOD", high_risk=high,
        probability=round(probability, 4), decision_threshold=THRESHOLD, flood_stage_ft=FLOOD_STAGE_FT,
        features_used={k: round(float(v), 6) for k, v in row.iloc[0].items()},
        rule_check=RuleCheck(expected_level_ft=round(expected, 2), above_flood_stage=expected >= FLOOD_STAGE_FT,
                             agrees_with_model=(expected >= FLOOD_STAGE_FT) == high),
        warnings=warnings, model_name=META["model_name"], model_version=META["model_version"], message=ADVICE)


@app.post("/predict-3day", response_model=Prediction3DayResponse)
def predict_3day(req: Prediction3DayRequest):
    model = state["model3"]
    if model is None:
        raise HTTPException(status_code=503, detail="3-day model is not available")
    issue_date = req.forecast_date - timedelta(days=3)
    feats = features_3day(req.levels_ft, req.flows_cfs, issue_date)
    row = pd.DataFrame([feats])[FEATURES3]
    probability = float(model.predict_proba(row)[0, 1])
    high = probability >= THRESHOLD3

    warnings = []
    lo, hi = META["training_ranges"]["stage_ft"]
    if not all(lo <= v <= hi for v in req.levels_ft):
        warnings.append(f"Some river levels are outside the training range {lo}-{hi} ft; the result is less reliable.")
    if issue_date > today():
        warnings.append("The last reading date is in the future, so the levels are treated as expected levels "
                        "(a what-if scenario), not measured ones.")

    level_days = [issue_date - timedelta(days=N_LEVELS - 1 - i) for i in range(N_LEVELS)]
    flow_days = [issue_date - timedelta(days=N_FLOWS - 1 - i) for i in range(N_FLOWS)]
    log.info("3-day prediction ok: forecast_date=%s high_risk=%s", req.forecast_date, high)
    return Prediction3DayResponse(
        forecast_date=req.forecast_date, issue_date=issue_date, horizon_days=3,
        flood_risk="HIGH RISK OF FLOOD" if high else "NO HIGH RISK OF FLOOD", high_risk=high,
        probability=round(probability, 4), decision_threshold=THRESHOLD3, flood_stage_ft=FLOOD_STAGE_FT,
        levels_used={str(d): v for d, v in zip(level_days, req.levels_ft)},
        flows_used={str(d): v for d, v in zip(flow_days, req.flows_cfs)},
        features_used={k: round(float(v), 6) for k, v in row.iloc[0].items()},
        warnings=warnings, model_name=f"{META3['model']} (3 days ahead)", message=ADVICE)
