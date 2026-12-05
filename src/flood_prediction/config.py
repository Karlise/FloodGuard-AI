"""FloodGuard-AI: all settings and paths of the project in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT_NAME = "FloodGuard-AI"

# ---- station, task and target ----
SITE = "03303280"                     # USGS: Ohio River at Cannelton Dam, Indiana (NOAA id CNNI3)
FLOOD_STAGE_FT = 42.0                 # NOAA minor flood stage
HORIZON = 3                           # we warn 3 days ahead
TARGET = "flood_in_3_days"            # 1 if the mean river level on day t+3 is >= 42 ft
FUTURE_STAGE = "stage_in_3_days_ft"   # the level on day t+3 (used only to build the label, never a feature)
SEED = 42
START, END = "2000-01-01", "2025-12-31"
TEST_START = "2021-01-01"             # train = 2000-2020, test = 2021-2025
DATA_URL = (
    "https://waterservices.usgs.gov/nwis/dv/?format=json&sites=03303280"
    "&startDT=2000-01-01&endDT=2025-12-31&parameterCd=00060,00065"
    "&statCd=00001,00003&siteStatus=all"
)

# ---- the 17 engineered features, all known on day t (no future values) ----
FEATURE_GROUPS = {
    "level":   ["stage_ft"],                                            # how high the river is now
    "trend":   ["stage_change_1d", "stage_change_3d"],                  # is it rising, and how fast
    "season":  ["day_of_year_sin", "day_of_year_cos"],                  # time of year (floods: Feb-Apr)
    "history": ["stage_lag_1d", "stage_lag_2d", "stage_lag_3d", "stage_lag_7d",
                "stage_mean_3d", "stage_mean_7d", "stage_max_7d"],      # the level over the last week
    "flow":    ["discharge_cfs", "discharge_lag_1d", "discharge_mean_3d", "discharge_mean_7d",  # water volume
                "discharge_growth_1d"],                                  # how fast the flow is growing
}
FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]

# ---- the metric we optimise ----
# F2 weights recall twice as much as precision: a missed flood is worse than a false alarm.
BETA = 2

# ---- folders (pipeline order) ----
DATA = ROOT / "data"
RAW_DIR = DATA / "raw"                 # 1. USGS download, never edited
PROCESSED_DIR = DATA / "processed"     # 1. daily table + engineered features + 3-day label
SPLIT_DIR = DATA / "split"             # 2. chronological train / test
CLEAN_DIR = DATA / "clean"             # 3. cleaned train / test
FEATURES_DIR = DATA / "features"       # 4. final train / test with the chosen features
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_FILE = RAW_DIR / "usgs_03303280_2000_2025.json"
FEATURE_REPORT = REPORTS_DIR / "feature_selection.json"   # written by step 4, read by steps 5-6
MODEL_FILE = MODELS_DIR / "floodguard_model.joblib"       # the one final model, used by the web app
MODEL_META = MODELS_DIR / "floodguard_model_metadata.json"
