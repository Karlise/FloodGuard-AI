# Next-Day Flood Prediction: Ohio River at Cannelton

Week 1 project for *Advanced Applied AI* (Classes 1–5). The model predicts whether the river at
USGS gauge **03303280** (Ohio River at Cannelton Dam, Indiana) will be at or above the **42 ft flood stage tomorrow**.
A small web app serves the model.

**Start here:** [`notebooks/flood_prediction.ipynb`](notebooks/flood_prediction.ipynb) runs the whole project in order,
with explanations, tables and charts.

## Project structure
```
Flood predection/
├── notebooks/
│   └── flood_prediction.ipynb     the whole project, step by step (Class 1 → 5)
├── src/flood_prediction/          pipeline code, one file per step
│   ├── config.py                  settings and folder paths
│   ├── data.py                    1. raw USGS data → daily table + 16 features
│   ├── split.py                   2. chronological train (2000–2020) / test (2021–2025)
│   ├── cleaning.py                3. missing values, leakage columns, quality flags
│   ├── feature_selection.py       4. keep features with |r| < 0.5
│   ├── baseline.py                5. four baseline models (Class 3)
│   ├── model_selection.py         6. tune + compare models, save the API model (Class 4)
│   ├── logistic_v3.py             7. experiment: Logistic Regression on 5 features (|r| ≤ 0.79)
│   ├── horizon3.py                8. 3-day dataset + exploration of many models
│   ├── compare_3day.py            9. FINAL 3-day model: baseline vs 3 challengers (incl. linear trend rule)
│   ├── plots.py                   shared chart: accuracy, precision, recall, F1 per model
│   └── pipeline.py                runs steps 1–9 in order
├── data/
│   ├── raw/                       USGS download + provenance (never edited)
│   ├── processed/                 daily_observations.csv, flood_model_data.csv
│   ├── split/                     train.csv, test.csv
│   ├── clean/                     train_clean.csv, test_clean.csv (17 features)
│   └── features/
│       ├── v1_strict/             strict |r| < 0.5 version (not used)
│       ├── v2_level_trend/        FINAL dataset: 4 features + target
│       └── v3_relaxed_079/        experiment: 5 features, |r| ≤ 0.79
│   horizon3/                      3-day-ahead train / test
├── models/
│   ├── flood_model.joblib         tuned Logistic Regression, used by the API
│   ├── flood_model_metadata.json  threshold, features, test scores
│   ├── logreg_v3.joblib           5-feature experiment (not used by the API)
│   ├── flood_model_3day.joblib    FINAL 3-day model (Logistic Regression baseline, 16 features)
│   └── baseline_* / model_selection_metadata.json
├── reports/
│   ├── figures/                   all charts (correlation, outliers, distribution, confusion matrices …)
│   ├── baseline_report.md         Class 3 report
│   ├── model_selection_report.md  Class 4 report
│   ├── baseline/, model_selection/  metrics as CSV
│   └── data_quality.json, cleaning_report.json, feature_selection.json
├── api/
│   ├── app.py                     FastAPI: /predict-3day (main), /predict (next day), /health, /model-info, page at /
│   └── ui/index.html              web page with two tabs: 3-day forecast and next-day forecast
├── tests/                         56 tests (data, cleaning, feature selection, API)
├── run.sh                         short commands (below)
└── requirements.txt
```

## Setup (once)
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name flood-prediction --display-name "Python (Flood prediction)"
```
The kernel step lets Jupyter or VS Code run the notebook with this environment ("Python (Flood prediction)").

## Commands
| Command | What it does |
|---|---|
| `bash run.sh pipeline` | Runs all steps from raw data to the saved model (about 1 minute) |
| `bash run.sh notebook` | Re-runs the notebook and saves its outputs |
| `bash run.sh app` | Starts the web app at http://127.0.0.1:8001/ (API docs at `/docs`) |

## Web app
| Tab / endpoint | Model | You enter |
|---|---|---|
| **3-day forecast** · `POST /predict-3day` | final 3-day Logistic Regression (16 features) | date to check + river level on 8 days + river flow on 7 days |
| Next-day forecast · `POST /predict` | 1-day Logistic Regression (4 features) | date to check + river level on 2 days |

The date to check must be today or later. The result is **HIGH RISK OF FLOOD** or **NO HIGH RISK OF FLOOD** with the probability.
The 3-day tab draws the levels you enter against the 42 ft flood stage.
| `bash run.sh test` | Runs all tests |

## Results (test years 2021–2025)
### Next day (1,806 days, 22 flood days)
| Model | Accuracy | Precision | Recall | F1 | Missed floods | False alarms |
|---|---|---|---|---|---|---|
| Majority class (always "no flood") | 0.988 | 0.00 | 0.00 | 0.00 | 22 | 0 |
| Persistence (flood today → flood tomorrow) | 0.997 | 0.86 | 0.86 | 0.86 | 3 | 3 |
| Linear trend rule (level + 1-day change ≥ 42 ft) | 0.998 | 0.88 | 1.00 | 0.94 | 0 | 3 |
| Logistic Regression baseline (threshold 0.5) | 0.990 | 0.55 | 1.00 | 0.71 | 0 | 18 |
| **Logistic Regression tuned (C = 10, threshold 0.85), next-day API model** | **0.998** | **0.85** | **1.00** | **0.92** | **0** | **4** |
| Logistic Regression, 5 features with \|r\| ≤ 0.79 (C = 100, threshold 0.40) | 0.997 | 0.79 | 1.00 | 0.88 | 0 | 6 |

### Flood in 3 days (1,800 days, 22 flood days), main model
Final comparison of 4 models (`bash run.sh pipeline`, step 9): 3 ML models on 16 features + the linear trend rule.
Decision: **keep the baseline**, because no challenger beat it in train cross-validation.
| Model | Accuracy | Precision | Recall | F1 | Missed floods | False alarms | Train-CV F1 (decision) |
|---|---|---|---|---|---|---|---|
| **Logistic Regression (baseline, C = 0.01, threshold 0.90), 3-day API model** | **0.987** | **0.49** | **0.82** | **0.61** | **4** | **19** | **0.74** |
| Random Forest (threshold 0.04) | 0.951 | 0.19 | 0.91 | 0.31 | 2 | 86 | 0.37 |
| Gradient Boosting (threshold 0.90) | 0.990 | 0.57 | 0.77 | 0.65 | 5 | 13 | 0.58 (recall 0.48) |
| Linear trend rule (level + 3 × 1-day change ≥ 42 ft) | 0.969 | 0.27 | 0.86 | 0.41 | 3 | 52 | 0.56 |

Charts with all 4 metrics per model: `reports/figures/*_metrics*.png`.

**Features:** next-day model: `stage_ft`, `stage_change_1d`, `day_of_year_cos`, `day_of_year_sin`. 3-day model: all 16 past-only features (river level and flow, lags, changes, 3- and 7-day means and maximum, season).
**Target:** `flood_stage_next_day`.

## Data source and limits
USGS National Water Information System, station 03303280, daily means 2000–2025 (public domain, credit USGS).
Flood stage 42 ft from NOAA (gauge CNNI3). One gauge and daily means only, with a one-day horizon. The model leans on
season, because most training floods were in February–April. Advisory only: always follow official National Weather Service warnings.

Older files from earlier versions of this project were moved, not deleted, to the folder
`../Flood predection_archive/`.
