# FloodGuard-AI: 3-day flood warning for the Ohio River at Cannelton

Week 1 project for *Advanced Applied AI* (Classes 1–5). FloodGuard-AI predicts whether the river at USGS gauge
**03303280** (Ohio River at Cannelton Dam, Indiana) will be at or above the **42 ft flood stage 3 days from now**,
using the last 8 days of river level and the last 2 days of river flow. A web app serves the model.

**Start here:** [`notebooks/flood_prediction.ipynb`](notebooks/flood_prediction.ipynb) runs the whole project in order,
with explanations, tables and charts.

## The one decision: 3 days ahead
An earlier version also had a next-day model. It was dropped:
* **Time to act.** One day of notice is too short; FloodGuard-AI warned 2 days before each of the 3 test-year floods began.
* **The AI adds value at 3 days.** For the next day, a simple rule (level + today's rise ≥ 42 ft) was already about 0.99
  accurate. At 3 days the rule breaks down (52 false alarms) and the model is clearly better (22 false alarms).

The old work is kept in `../Flood predection_archive/v1_next_day_and_3day_2026-12-03/`.

## Main metric: F2
Floods are rare (about 1.5% of days), so accuracy is misleading: always saying "no flood" is 98.8% accurate and catches
nothing. We report accuracy, precision, recall, F1 and **F2**, and decide with **F2**, which counts recall (floods caught)
twice as much as precision (warnings that were right), because a missed flood is worse than a false alarm.

## Project structure
```
Flood predection/
├── notebooks/
│   └── flood_prediction.ipynb     the whole project, step by step (Class 1 → 5)
├── src/flood_prediction/          pipeline code, one file per step
│   ├── config.py                  settings, the 16 engineered features, folder paths
│   ├── data.py                    1. raw USGS data → daily table + 17 features + 3-day label
│   ├── split.py                   2. chronological train (2000–2020) / test (2021–2025)
│   ├── cleaning.py                3. missing values, leakage columns, quality flags
│   ├── features.py                4. exploration charts + keep features with |r| ≤ 0.7
│   ├── baseline.py                5. four baselines (Class 3)
│   ├── model_selection.py         6. FINAL model: baseline vs 3 challengers, lead time (Class 4)
│   ├── evaluation.py              shared: metrics incl. F2, threshold choice, rules, lead time
│   ├── plots.py                   shared chart: accuracy, precision, recall, F1, F2 per model
│   └── pipeline.py                runs steps 1–6 in order
├── data/
│   ├── raw/                       USGS download + provenance (never edited)
│   ├── processed/                 daily_observations.csv, flood_model_data.csv
│   ├── split/                     train.csv, test.csv
│   ├── clean/                     train_clean.csv, test_clean.csv
│   └── features/                  FINAL train.csv, test.csv (6 kept features + target)
├── models/
│   ├── floodguard_model.joblib    the final model, used by the web app
│   ├── floodguard_model_metadata.json  threshold, features, scores, lead time, input ranges
│   └── baseline_logistic_regression.joblib
├── reports/
│   ├── figures/                   all charts
│   ├── baseline_report.md, model_selection_report.md
│   ├── baseline/, model_selection/  metrics as CSV, test predictions, lead time per flood
│   └── data_quality.json, cleaning_report.json, feature_selection.json
├── api/
│   ├── app.py                     FastAPI: /predict, /model-info, /health, page at /
│   └── ui/index.html              the FloodGuard-AI web page
├── slides/                        FloodGuard-AI_presentation.pptx (+ the script that builds it)
├── tests/                         data, cleaning, models, API (incl. every kind of wrong input)
├── run.sh                         short commands (below)
└── requirements.txt
```

## Setup (once)
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name flood-prediction --display-name "Python (Flood prediction)"
```

## Commands
| Command | What it does |
|---|---|
| `bash run.sh pipeline` | Runs all 6 steps from raw data to the saved model (about 1 minute) |
| `bash run.sh notebook` | Re-runs the notebook and saves its outputs |
| `bash run.sh app` | Starts the web app at http://127.0.0.1:8001/ (API docs at `/docs`) |
| `bash run.sh test` | Runs all tests |
| `bash run.sh slides` | Rebuilds `slides/FloodGuard-AI_presentation.pptx` from the latest reports and charts |

## Web app
1. The page always forecasts **3 days from today**. It shows which 8 reading days it needs: the 8 days up to today.
2. Enter (or paste from a spreadsheet, or load a real example) the river level for 8 days and the river flow for the last 2.
3. Press **Check flood risk**: HIGH RISK OF FLOOD / NO HIGH RISK OF FLOOD, the probability, a chart, what drove the
   result, and what to do next. Between 50% and the 92% warning threshold the page shows "Elevated: watch the river".
4. **Safety rule:** if the last reading is already 42 ft or more, the river is flooding now and the page always shows
   HIGH RISK OF FLOOD ("Flooding now"), whatever the 3-day probability.

Every input is checked as you type and again by the API. The checks catch:
* letters, text, empty boxes
* a wrong forecast date (it must be today + 3 days)
* impossible levels (below 0 or above 80 ft)
* a flow typed in the level box
* a flow typed in thousands (426 instead of 426,000)
* a one-day jump over 15 ft
* a high level with a tiny flow
* missing or extra days, and broken requests

Unusual but possible values are accepted with a warning.

## Results
### Feature engineering (step 4): keep features with |r| ≤ 0.7
17 features are engineered from the raw data. A feature is kept only if its correlation with every kept feature is
**|r| ≤ 0.7** (train only; river level and its 1-day change first). **6 features remain:**
`stage_ft`, `stage_change_1d`, `day_of_year_sin`, `day_of_year_cos`, `stage_lag_7d`, `discharge_growth_1d`
(how fast the flow grows from one day to the next, ln(flow today / flow yesterday); r = 0.54 with the 1-day rise).
Raw river flow (r = 0.99 with the level), the other lags and the 3- and 7-day means and maximum (r ≥ 0.87) and the
3-day change (r = 0.80 with the 1-day change) are dropped because they repeat the same information.

### Final model (step 6), test years 2021–2025 (1,800 days, 22 flood days)
Decision rule: keep the Logistic Regression baseline unless a challenger's train-CV F2 is more than 0.01 higher.
Decision: **keep the baseline**.
| Model | Accuracy | Precision | Recall | F1 | **F2** | Missed floods | False alarms | Train-CV F2 |
|---|---|---|---|---|---|---|---|---|
| **Logistic Regression (threshold 0.92), FloodGuard-AI** | **0.986** | **0.46** | **0.86** | **0.60** | **0.74** | **3** | **22** | **0.81** |
| Random Forest | 0.953 | 0.20 | 0.95 | 0.33 | 0.54 | 1 | 84 | 0.61 |
| Gradient Boosting | 0.963 | 0.23 | 0.86 | 0.37 | 0.56 | 3 | 63 | 0.67 |
| Linear trend rule (level + 3 × 1-day change ≥ 42 ft) | 0.969 | 0.27 | 0.86 | 0.41 | 0.60 | 3 | 52 | 0.73 |

With the app's safety rule (always warn when the river is already ≥ 42 ft): 19 of 22 flood days caught, 24 false alarms, F2 0.73.

**Lead time on the real floods of the test years:**

| Flood | Peak | Flood days warned | Notice before it began |
|---|---|---|---|
| 3–9 Mar 2021 | 46.0 ft | 6 of 7 | 2 days |
| 18–23 Feb 2025 | 46.1 ft | 5 of 6 | 2 days |
| 6–14 Apr 2025 | 51.0 ft | 8 of 9 | 2 days |

## Data source and limits
USGS National Water Information System, station 03303280, daily means 2000–2025 (public domain, credit USGS).
Flood stage 42 ft from NOAA (gauge CNNI3).
* One gauge and daily means only. Very sudden rises can be flagged late; rainfall and upstream gauges would help most.
* The test years hold only 3 flood events, so test scores move a lot with a single day.
* Advisory only: always follow official National Weather Service flood warnings.
