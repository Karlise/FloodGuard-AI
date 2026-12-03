"""All settings and paths of the project in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# ---- station and target ----
SITE = "03303280"                     # USGS: Ohio River at Cannelton Dam, Indiana (NOAA id CNNI3)
FLOOD_STAGE_FT = 42.0                 # NOAA minor flood stage
TARGET = "flood_stage_next_day"       # 1 if tomorrow's mean river level >= 42 ft
SEED = 42
START, END = "2000-01-01", "2025-12-31"
TEST_START = "2021-01-01"             # train = 2000-2020, test = 2021-2025
DATA_URL = (
    "https://waterservices.usgs.gov/nwis/dv/?format=json&sites=03303280"
    "&startDT=2000-01-01&endDT=2025-12-31&parameterCd=00060,00065"
    "&statCd=00001,00003&siteStatus=all"
)

# ---- the 16 engineered features built from the raw data (before cleaning/selection) ----
FEATURES = [
    "stage_ft", "discharge_cfs", "stage_lag_1d", "stage_lag_2d",
    "stage_lag_3d", "stage_lag_7d", "discharge_lag_1d",
    "stage_change_1d", "stage_change_3d", "stage_mean_3d",
    "stage_mean_7d", "stage_max_7d", "discharge_mean_3d",
    "discharge_mean_7d", "day_of_year_sin", "day_of_year_cos",
]

# ---- folders (pipeline order) ----
DATA = ROOT / "data"
RAW_DIR = DATA / "raw"                 # 1. USGS download, never edited
PROCESSED_DIR = DATA / "processed"     # 2. daily table + engineered features
SPLIT_DIR = DATA / "split"             # 3. chronological train / test
CLEAN_DIR = DATA / "clean"             # 4. cleaned train / test
FEATURES_DIR = DATA / "features"       # 5. feature-selected versions (v2_level_trend = final)
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_FILE = RAW_DIR / "usgs_03303280_2000_2025.json"
FINAL_VERSION = "v2_level_trend"
FINAL_DIR = FEATURES_DIR / FINAL_VERSION
FINAL_FEATURES = ["stage_ft", "stage_change_1d", "day_of_year_cos", "day_of_year_sin"]
