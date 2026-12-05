"""FloodGuard-AI API: flood risk 3 days ahead for the Ohio River at Cannelton, Indiana (USGS 03303280).

POST /predict      forecast_date (= today + 3 days) + the river level on the 8 days up to today + the river
                   flow on the last 2 of those days  ->  "HIGH RISK OF FLOOD" / "NO HIGH RISK OF FLOOD",
                   probability, what drove the result, and warnings about unusual inputs
GET  /model-info   model, features, threshold, scores (accuracy, precision, recall, F1, F2), input rules
GET  /health       is the model loaded?
GET  /             the FloodGuard-AI web page

Every input is checked before it reaches the model: wrong types (text, true/false, empty), wrong number of
days, impossible values (negative, above 80 ft, a flow typed into a level box, a flow typed in thousands,
a high level with a tiny flow), impossible one-day jumps and dates outside the allowed window are rejected with a clear message. Values that are possible but
outside what the model saw in training are accepted with a warning.

Safety rule: if the last reading is already at or above the 42 ft flood stage, the answer is always
HIGH RISK OF FLOOD ("flooding now"), whatever the 3-day probability.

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
MODELS = HERE.parent / "models"                         # written by flood_prediction.model_selection
MODEL_FILE = MODELS / "floodguard_model.joblib"
META = json.loads((MODELS / "floodguard_model_metadata.json").read_text())
FEATURES = META["features"]
THRESHOLD = float(META["decision_threshold"])
FLOOD_STAGE_FT = float(META["flood_stage_ft"])
HORIZON = int(META["horizon_days"])
N_LEVELS = 8                                            # days of history: today back to 7 days before
N_FLOWS = 2                                             # flow on the day before and on the last reading day
SEEN = META["input_ranges_seen_in_training"]
TIMEZONE = os.getenv("FLOOD_API_TIMEZONE")              # e.g. "America/Chicago"; default = this computer's date
ADVICE = ("Advisory only. Based on daily mean river level at Cannelton, Indiana. "
          "Always follow official National Weather Service flood warnings.")

# hard limits: outside these a value is impossible or almost certainly typed in the wrong unit/box
LEVEL_MIN, LEVEL_MAX = 0.0, 80.0             # ft (record at this gauge is about 51 ft)
MAX_DAILY_JUMP = 15.0                        # ft in one day (largest ever recorded is about 10 ft)
FLOW_MIN, FLOW_MAX = 1_000.0, 2_000_000.0    # ft³/s (lowest ever about 1,570; highest about 784,000)
ELEVATED = 0.5                               # below the warning threshold but worth watching

log = logging.getLogger("floodguard")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
state = {"model": None}

GROUPS = {   # model feature -> group shown to the user
    "stage_ft": "level", "stage_change_1d": "trend", "stage_change_3d": "trend",
    "day_of_year_sin": "season", "day_of_year_cos": "season",
    **{f: "history" for f in ("stage_lag_1d", "stage_lag_2d", "stage_lag_3d", "stage_lag_7d", "stage_mean_3d",
                              "stage_mean_7d", "stage_max_7d")},
    **{f: "flow" for f in ("discharge_cfs", "discharge_lag_1d", "discharge_mean_3d", "discharge_mean_7d",
                           "discharge_growth_1d")},
}
GROUP_TEXT = {"level": "River level now", "trend": "How fast the river is rising", "season": "Time of year",
              "history": "River level a week ago", "flow": "How fast the river flow is growing"}


def today() -> date:
    """'Today' used for date validation (tests replace this function)."""
    return datetime.now(ZoneInfo(TIMEZONE)).date() if TIMEZONE else date.today()


# ---------- request / response ----------
# strict=True: "12" (text), true/false and null are refused instead of being silently converted
Number = Annotated[float, Field(strict=True, allow_inf_nan=False)]


class PredictionRequest(BaseModel):
    """River level on 8 days (oldest first) and river flow on the last 2 of them. The last day is the
    last reading day; the forecast is for 3 days after it."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "forecast_date": str(date.today() + timedelta(days=HORIZON)),
        "levels_ft": [18.53, 19.48, 20.93, 24.48, 27.32, 28.66, 31.04, 36.81],
        "flows_cfs": [312000, 426000]}})

    forecast_date: date = Field(description=f"The forecast day: always today + {HORIZON} days (YYYY-MM-DD); "
                                                "the readings end today")
    levels_ft: list[Number] = Field(min_length=N_LEVELS, max_length=N_LEVELS,
                                    description=f"Daily mean river level (ft) on the {N_LEVELS} days ending "
                                                f"{HORIZON} days before forecast_date, oldest first")
    flows_cfs: list[Number] = Field(min_length=N_FLOWS, max_length=N_FLOWS,
                                    description="Daily mean river flow (ft³/s) on the day before the last reading "
                                                "day and on the last reading day")

    @field_validator("forecast_date", mode="before")
    @classmethod
    def date_is_text(cls, value):
        # only "YYYY-MM-DD" text; numbers (which pydantic would read as timestamps) are refused
        if not isinstance(value, (str, date)):
            raise ValueError("Date to check must be a date written as YYYY-MM-DD")
        return value

    @field_validator("forecast_date")
    @classmethod
    def date_in_window(cls, value: date) -> date:
        target = today() + timedelta(days=HORIZON)
        if value < today():
            raise ValueError(f"The forecast date {value:%d %b %Y} is in the past. FloodGuard-AI forecasts {HORIZON} days "
                             f"after today: use {target:%Y-%m-%d}")
        if value != target:
            raise ValueError(f"FloodGuard-AI always forecasts exactly {HORIZON} days after today, from readings that end "
                             f"today: the forecast date must be {target:%Y-%m-%d}, not {value:%Y-%m-%d}")
        return value

    @field_validator("levels_ft")
    @classmethod
    def levels_possible(cls, values: list[float]) -> list[float]:
        for i, v in enumerate(values, start=1):
            if v > 1000:
                raise ValueError(f"Day {i}: {v:,.0f} looks like a river flow (ft³/s), not a level in feet. "
                                 "Enter the river level, e.g. 24.5")
            if not LEVEL_MIN <= v <= LEVEL_MAX:
                raise ValueError(f"Day {i}: river level must be between {LEVEL_MIN:.0f} and {LEVEL_MAX:.0f} ft "
                                 f"(you entered {v:g})")
        for i, (a, b) in enumerate(zip(values, values[1:]), start=2):
            if abs(b - a) > MAX_DAILY_JUMP:
                raise ValueError(f"Day {i}: the level changes by {b - a:+.1f} ft in one day; the largest change ever "
                                 f"recorded here is about {SEEN['daily_level_change_ft']:.0f} ft. Please check the value")
        return values

    @field_validator("flows_cfs")
    @classmethod
    def flows_possible(cls, values: list[float]) -> list[float]:
        for i, v in enumerate(values, start=N_LEVELS - N_FLOWS + 1):
            if 0 < v < FLOW_MIN:
                raise ValueError(f"Day {i}: a flow of {v:g} ft³/s is far too low for the Ohio River. Flow is in cubic "
                                 "feet per second, e.g. 150000. Did you type it in thousands?")
            if not FLOW_MIN <= v <= FLOW_MAX:
                raise ValueError(f"Day {i}: river flow must be between {FLOW_MIN:,.0f} and {FLOW_MAX:,.0f} ft³/s "
                                 f"(you entered {v:g})")
        return values

    @model_validator(mode="after")
    def level_and_flow_agree(self):
        # high water always comes with high flow: a big mismatch means swapped or mistyped boxes
        for i, (lv, fl) in enumerate(zip(self.levels_ft[-N_FLOWS:], self.flows_cfs), start=N_LEVELS - N_FLOWS + 1):
            if lv >= 35 and fl < 60_000:
                raise ValueError(f"Day {i}: a level of {lv:g} ft with a flow of only {fl:,.0f} ft³/s does not match "
                                 "this river (high water always comes with high flow). Please check both values")
        return self


class Driver(BaseModel):
    factor: str
    effect: str             # "raises risk" / "lowers risk"
    strength: float         # share of the total push, 0-1


class PredictionResponse(BaseModel):
    forecast_date: date
    readings_from: date
    readings_to: date
    horizon_days: int
    flood_risk: str
    high_risk: bool
    risk_band: str          # "flooding" (already >= 42 ft), "high" (>= threshold), "elevated" (>= 0.5), "low"
    flooding_now: bool
    probability: float
    decision_threshold: float
    flood_stage_ft: float
    last_level_ft: float
    change_last_day_ft: float
    trend_projection_ft: float
    drivers: list[Driver]
    levels_used: dict[str, float]
    flows_used: dict[str, float]
    warnings: list[str]
    model_name: str
    model_version: str
    message: str


def features_from_readings(levels: list[float], flows: list[float], issue_date: date) -> dict[str, float]:
    """Features for issue_date (= last reading day). Same formulas as data.make_features."""
    s, q = levels, flows                      # s[7] = issue day, s[0] = 7 days before; q[1] = issue day
    angle = 2 * np.pi * (issue_date.timetuple().tm_yday - 1) / 365.25
    return {
        "stage_ft": s[7], "stage_lag_1d": s[6], "stage_lag_2d": s[5], "stage_lag_3d": s[4], "stage_lag_7d": s[0],
        "stage_change_1d": s[7] - s[6], "stage_change_3d": s[7] - s[4],
        "stage_mean_3d": float(np.mean(s[5:8])), "stage_mean_7d": float(np.mean(s[1:8])),
        "stage_max_7d": float(np.max(s[1:8])),
        "day_of_year_sin": float(np.sin(angle)), "day_of_year_cos": float(np.cos(angle)),
        "discharge_cfs": q[1], "discharge_lag_1d": q[0], "discharge_growth_1d": float(np.log(q[1] / q[0])),
    }


def explain(model, row: pd.DataFrame) -> list[Driver]:
    """What pushed the result up or down: Logistic Regression weight x scaled value, summed per group."""
    if not hasattr(model, "named_steps"):
        return []
    z = model.named_steps["scale"].transform(row)[0] * model.named_steps["model"].coef_[0]
    by_group = {}
    for f, v in zip(row.columns, z):
        g = GROUPS[f]
        by_group[g] = by_group.get(g, 0.0) + float(v)
    total = sum(abs(v) for v in by_group.values()) or 1.0
    ranked = sorted(by_group.items(), key=lambda kv: -abs(kv[1]))
    return [Driver(factor=GROUP_TEXT[g], effect="raises risk" if v > 0 else "lowers risk",
                   strength=round(abs(v) / total, 3)) for g, v in ranked[:3]]


def input_warnings(req: PredictionRequest, issue_date: date) -> list[str]:
    """Possible but unusual inputs: accepted, but the user should know the result is less certain."""
    out = []
    lo, hi = SEEN["level_ft"]
    odd = [v for v in req.levels_ft if not lo <= v <= hi]
    if odd:
        out.append(f"{len(odd)} river level(s) are outside the range seen in training ({lo:g}–{hi:g} ft); "
                   "the result is less certain.")
    jumps = [abs(b - a) for a, b in zip(req.levels_ft, req.levels_ft[1:])]
    if max(jumps) > SEEN["daily_level_change_ft"]:
        out.append(f"A one-day change of {max(jumps):.1f} ft is larger than any seen in training "
                   f"({SEEN['daily_level_change_ft']:g} ft). Please double-check the levels.")
    lo, hi = SEEN["flow_cfs"]
    odd = [v for v in req.flows_cfs if not lo <= v <= hi]
    if odd:
        out.append(f"{len(odd)} flow value(s) are outside the range seen in training ({lo:,.0f}–{hi:,.0f} ft³/s); "
                   "the result is less certain.")
    growth = float(np.log(req.flows_cfs[1] / req.flows_cfs[0]))
    lo, hi = SEEN["daily_flow_growth"]
    if not lo <= growth <= hi:
        out.append(f"The flow changes by a factor of {np.exp(growth):.1f} in one day, more than ever seen in "
                   "training. Please double-check the two flow values.")
    if len(set(req.levels_ft)) == 1:
        out.append("All 8 levels are identical. Real river readings almost always vary a little: "
                   "check that every day was filled in.")
    return out


# ---------- app ----------
@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        state["model"] = joblib.load(MODEL_FILE)      # trusted local artifact only
        log.info("model loaded: %s (%s)", META["model"], MODEL_FILE.name)
    except Exception:                                  # keep serving /health with status "unavailable"
        log.exception("model could not be loaded from %s", MODEL_FILE)
        state["model"] = None
    yield


app = FastAPI(title="FloodGuard-AI", version=META["model_version"], lifespan=lifespan,
              description="Flood risk 3 days ahead for the Ohio River at Cannelton, Indiana (USGS 03303280).")

FIELD_NAMES = {"forecast_date": "Date to check", "levels_ft": "River levels", "flows_cfs": "River flows"}
FRIENDLY = {   # pydantic error type -> plain message
    "float_type": "must be a number (digits only, for example 24.5)",
    "float_parsing": "must be a number (digits only, for example 24.5)",
    "finite_number": "must be a normal number (not infinity or NaN)",
    "too_short": "need exactly {n} values, one per day",
    "too_long": "need exactly {n} values, one per day",
    "list_type": "must be a list of numbers",
    "missing": "is missing",
    "date_type": "must be a date written as YYYY-MM-DD",
    "date_parsing": "must be a real date written as YYYY-MM-DD",
    "date_from_datetime_parsing": "must be a real date written as YYYY-MM-DD",
    "extra_forbidden": "is not an accepted field",
}


def friendly(e: dict) -> dict:
    """Turn one pydantic error into {field, message} in plain words."""
    if e["type"] == "json_invalid":
        return {"field": "body", "message": "The request is not valid JSON"}
    loc = [p for p in e["loc"] if p != "body"]
    field = loc[0] if loc else "body"
    label = FIELD_NAMES.get(field, f"'{field}'")
    if len(loc) > 1 and isinstance(loc[1], int):                  # one value in a list
        label = f"{label[:-1]} on day {loc[1] + 1 + (N_LEVELS - N_FLOWS if field == 'flows_cfs' else 0)}"
    kind = e["type"]
    if kind == "value_error":
        msg = e["msg"].removeprefix("Value error, ")
    elif kind in FRIENDLY:
        msg = f"{label} {FRIENDLY[kind].format(n=N_FLOWS if field == 'flows_cfs' else N_LEVELS)}"
    else:
        msg = f"{label}: {e['msg']}"
    return {"field": ".".join(str(p) for p in loc) or "body", "message": msg}


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    details = [friendly(e) for e in exc.errors()]
    log.info("request rejected: %s", [d["field"] for d in details])
    return JSONResponse(status_code=422, content={"error": "validation_error", "details": details})


@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(HERE / "ui/index.html")


@app.get("/health")
def health():
    ok = state["model"] is not None
    return {"status": "ok" if ok else "unavailable", "model_loaded": ok, "model": META["model"],
            "model_version": META["model_version"], "today": str(today())}


@app.get("/model-info")
def model_info():
    return {
        "name": "FloodGuard-AI", "station": "USGS 03303280, Ohio River at Cannelton Dam, Indiana",
        "question": f"Will the daily mean river level be at or above {FLOOD_STAGE_FT:g} ft {HORIZON} days after "
                    "the last reading?",
        **{k: META[k] for k in ("model", "model_version", "decision", "settings", "decision_threshold",
                                "flood_stage_ft", "horizon_days", "features", "main_metric", "trained_on",
                                "cv_train", "test", "test_flood_events", "input_ranges_seen_in_training")},
        "input_rules": {"forecast_date": f"today + {HORIZON} days (readings end today)",
                        "levels_ft": {"count": N_LEVELS, "min": LEVEL_MIN, "max": LEVEL_MAX,
                                      "max_daily_change": MAX_DAILY_JUMP},
                        "flows_cfs": {"count": N_FLOWS, "min": FLOW_MIN, "max": FLOW_MAX}},
        "safety_rule": f"always HIGH RISK OF FLOOD when the last reading is >= {FLOOD_STAGE_FT:g} ft",
        "app_with_safety_rule": META["app_flooding_now_rule"],
        "output_labels": ["HIGH RISK OF FLOOD", "NO HIGH RISK OF FLOOD"],
        "today": str(today()),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest):
    model = state["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="The model is not available")
    issue_date = req.forecast_date - timedelta(days=HORIZON)
    row = pd.DataFrame([features_from_readings(req.levels_ft, req.flows_cfs, issue_date)])[FEATURES]
    probability = float(model.predict_proba(row)[0, 1])
    flooding_now = req.levels_ft[-1] >= FLOOD_STAGE_FT        # safety rule: the river is already flooding
    high = flooding_now or probability >= THRESHOLD
    band = "flooding" if flooding_now else "high" if high else "elevated" if probability >= ELEVATED else "low"
    change = req.levels_ft[-1] - req.levels_ft[-2]
    level_days = [issue_date - timedelta(days=N_LEVELS - 1 - i) for i in range(N_LEVELS)]
    log.info("prediction: forecast_date=%s probability=%.3f band=%s", req.forecast_date, probability, band)
    return PredictionResponse(
        forecast_date=req.forecast_date, readings_from=level_days[0], readings_to=issue_date, horizon_days=HORIZON,
        flood_risk="HIGH RISK OF FLOOD" if high else "NO HIGH RISK OF FLOOD", high_risk=high, risk_band=band,
        flooding_now=flooding_now,
        probability=round(probability, 4), decision_threshold=THRESHOLD, flood_stage_ft=FLOOD_STAGE_FT,
        last_level_ft=req.levels_ft[-1], change_last_day_ft=round(change, 2),
        trend_projection_ft=round(req.levels_ft[-1] + HORIZON * change, 2),
        drivers=explain(model, row),
        levels_used={str(d): v for d, v in zip(level_days, req.levels_ft)},
        flows_used={str(d): v for d, v in zip(level_days[-N_FLOWS:], req.flows_cfs)},
        warnings=input_warnings(req, issue_date), model_name=META["model"], model_version=META["model_version"],
        message=ADVICE)
