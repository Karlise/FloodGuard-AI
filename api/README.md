# FloodGuard-AI: API and web page

Serves the final model from `src/flood_prediction/model_selection.py`: Logistic Regression (class_weight="balanced",
warning threshold 0.92 chosen for the best F2) on 5 river-level features (|r| ≤ 0.7), trained on USGS 03303280
(Ohio River at Cannelton) 2000–2020. Test 2021–2025: 19 of 22 flood days caught, 23 false alarms, F2 0.73;
2 days of notice before each of the 3 floods began.

## Start
From the project folder:
```bash
bash run.sh app
```
- Web page: http://127.0.0.1:8001/
- Interactive API docs: http://127.0.0.1:8001/docs

Stop it with Ctrl+C.

## Endpoints
| Method | Path | What it does |
|---|---|---|
| GET | `/` | The FloodGuard-AI web page |
| POST | `/predict` | Flood risk 3 days after the last reading |
| GET | `/model-info` | Model, features, threshold, scores (accuracy, precision, recall, F1, F2), lead time, input rules |
| GET | `/health` | Is the model loaded? What date is "today"? |

## POST /predict
```json
{"forecast_date": "2026-12-07",
 "levels_ft": [35.93, 37.67, 38.35, 37.89, 36.16, 33.32, 32.47, 37.26]}
```
| Field | Rule |
|---|---|
| `forecast_date` | The day to check, `YYYY-MM-DD`: **today or up to 3 days ahead** (readings can't be from the future) |
| `levels_ft` | exactly 8 daily mean river levels (ft), oldest first, ending **3 days before** `forecast_date`; 0–80 ft; no jump over 15 ft in one day |

The API builds the 5 model features itself (level, 1-day change, level 7 days before, season) with the same formulas
as `data.make_features`. A test checks that both give identical values.

Response (shortened), for the example above (real readings before the February 2025 flood):
```json
{"forecast_date": "2026-12-07", "readings_from": "2026-11-27", "readings_to": "2026-12-04", "horizon_days": 3,
 "flood_risk": "HIGH RISK OF FLOOD", "high_risk": true, "risk_band": "high",
 "probability": 0.93, "decision_threshold": 0.92, "flood_stage_ft": 42.0,
 "last_level_ft": 37.26, "change_last_day_ft": 4.79, "trend_projection_ft": 51.63,
 "drivers": [{"factor": "River level now", "effect": "raises risk", "strength": 0.6}, "..."],
 "warnings": [], "model_name": "Logistic Regression", "message": "Advisory only..."}
```
* `risk_band`: `high` (probability ≥ 0.92, the warning), `elevated` (≥ 0.50: watch the river), `low`.
* `drivers`: the 3 feature groups that pushed the probability most (Logistic Regression weight × scaled value).
* `trend_projection_ft`: the level if the last day's change continued for 3 days (for context only).

## Input checks
Rejected with `422` and `{"error": "validation_error", "details": [{"field": ..., "message": ...}]}`:

| Problem | Example message |
|---|---|
| text, letters, true/false, empty | "River level on day 4 must be a number (digits only, for example 24.5)" |
| date in the past / too far ahead / not real / not text | "The date to check must be today (03 Dec 2026) or later" |
| impossible level | "Day 1: river level must be between 0 and 80 ft" |
| a flow typed as a level | "Day 8: 426,000 looks like a river flow (ft³/s), not a level in feet" |
| one-day jump over 15 ft | "Day 8: the level changes by +24.0 ft in one day …" |
| wrong number of days, unknown fields, broken JSON | "River levels need exactly 8 values, one per day" |

Accepted with a warning in `warnings`:
* values outside the range seen in training
* a one-day change larger than any seen in training
* all days identical
* a last reading day after today

`503` if the model could not be loaded.

"Today" is this computer's date. To use another time zone, set `FLOOD_API_TIMEZONE`, for example `America/Chicago`.

## Tests
```bash
.venv/bin/python -m pytest tests/test_api.py -q
```
