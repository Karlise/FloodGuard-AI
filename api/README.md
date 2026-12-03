# Flood Risk API + web page

Uses the chosen ML model from `src/flood_prediction/model_selection.py`: tuned Logistic Regression (C=10, class_weight="balanced",
warning threshold 0.85), trained on USGS 03303280 (Ohio River at Cannelton) 2000–2020.
Test 2021–2025: 22/22 flood days caught, 4 false alarms (F1 0.917).

## Start
From the project folder:
```bash
.venv/bin/python -m uvicorn api.app:app --host 127.0.0.1 --port 8001
```
- Web page: http://127.0.0.1:8001/
- Interactive API docs: http://127.0.0.1:8001/docs

Stop it with Ctrl+C. (The older project backend uses port 8000, so both can run together.)

## Endpoints
| Method | Path | What it does |
|---|---|---|
| GET | `/` | Web page: enter data, get the result |
| GET | `/health` | Is the model loaded? What date is "today"? |
| GET | `/model-info` | Model, threshold, training ranges, test scores |
| POST | `/predict-3day` | **Main:** flood risk 3 days ahead (final 3-day model) |
| POST | `/predict` | Flood risk for the next day |

## POST /predict-3day (main)
```json
{"forecast_date": "2027-03-04",
 "levels_ft": [18.53, 19.48, 20.93, 24.48, 27.32, 28.66, 31.04, 36.81],
 "flows_cfs": [171000, 198000, 251000, 286000, 295000, 312000, 426000]}
```
* `levels_ft`: 8 daily mean river levels (ft), oldest first, ending **3 days before** `forecast_date` (0–80 ft).
* `flows_cfs`: 7 daily mean river flows (ft³/s), oldest first, ending on the same day (0–2,000,000).
* The API builds the 16 training features (lags, changes, 3- and 7-day means and maximum, season) itself.
* The response has `flood_risk`, `high_risk`, `probability` (warning at 0.90), `issue_date`, the levels and flows with their dates, and `warnings`.
  This example (the real March 2021 flood start) returns **HIGH RISK OF FLOOD** (94%).

## POST /predict (next day)
You give the river level on **two consecutive days**; the API predicts the **next day**.

Request:
```json
{"forecast_date": "2026-12-03", "level_2_days_before_ft": 40.0, "level_1_day_before_ft": 41.5}
```
| Field | Rule |
|---|---|
| `forecast_date` | The day you want the risk for. **Must be today or a future date** (max 365 days ahead). |
| `level_2_days_before_ft` | Mean river level (ft) 2 days before `forecast_date` (e.g. 1 Dec), 0–80 |
| `level_1_day_before_ft` | Mean river level (ft) 1 day before `forecast_date` (e.g. 2 Dec), 0–80 |

The two levels may not differ by more than 30 ft. The API computes the model features itself:
`stage_ft` = level 1 day before, `stage_change_1d` = level 1 day before − level 2 days before,
and `day_of_year_cos` / `day_of_year_sin` from the date (same formulas as in training).

Response (shortened):
```json
{"forecast_date": "2027-03-11", "observation_date": "2027-03-10",
 "levels_used": {"2027-03-09": 40.0, "2027-03-10": 41.5},
 "flood_risk": "HIGH RISK OF FLOOD", "high_risk": true, "probability": 0.9895, "decision_threshold": 0.85,
 "rule_check": {"expected_level_ft": 43.0, "above_flood_stage": true, "agrees_with_model": true},
 "warnings": [], "model_name": "Logistic Regression (tuned)", "model_version": "1.0.0", "message": "Advisory only..."}
```
`flood_risk` is `"HIGH RISK OF FLOOD"` when probability ≥ 0.85, otherwise `"NO HIGH RISK OF FLOOD"`.

Errors: `422` with `{"error": "validation_error", "details": [{"field": ..., "message": ...}]}`
for past dates, missing/extra fields, wrong types or impossible values; `503` if the model is not loaded.

"Today" is this computer's date. To use another time zone set `FLOOD_API_TIMEZONE`, e.g. `America/Chicago`.

## Warnings in the response
- readings outside the training range (less reliable)
- `forecast_date` more than one day ahead (readings treated as a scenario)

Whether the model agrees with the simple trend rule (level + change ≥ 42 ft) is reported only in
`rule_check.agrees_with_model`, not as a warning. They disagree most in late autumn and early winter,
because most training floods were in February–April and the model leans on season.

## Tests
```bash
.venv/bin/python -m pytest tests/test_api.py -q
```
