"""Step 3 - clean the train/test parts (Class 2).

Input : data/split/{train,test}.csv
Output: data/clean/{train_clean,test_clean}.csv
        reports/cleaning_report.json  (every decision + numbers, re-used at prediction time)

Rules from Week 1 / Class 2:
  * never edit the raw file; every change is in code and logged
  * remove only confirmed problems; flag extreme values, don't delete them
  * learn every statistic (here: medians) from the TRAIN part only, then apply it to test
  * never keep information from the future as a column the model could use

Run from the project folder:
    .venv/bin/python -m flood_prediction.cleaning
"""
import json

import numpy as np
import pandas as pd

from flood_prediction.config import (CLEAN_DIR, FEATURES, FLOOD_STAGE_FT, PROCESSED_DIR, REPORTS_DIR,
                                     ROOT, SPLIT_DIR, TARGET, FUTURE_STAGE)

REPORT = REPORTS_DIR / "cleaning_report.json"
OBSERVATIONS = PROCESSED_DIR / "daily_observations.csv"

MISSING_FLAG = "history_incomplete"            # 1 = some past values were missing and filled
MODEL_FEATURES = FEATURES + [MISSING_FLAG]     # candidate model inputs (18 columns)
LEAKY_COLUMNS = [FUTURE_STAGE, "target_date"]        # the level / date of day t+3: never a feature
INFO_COLUMNS = ["date", "flood_stage_today", "quality_flag"]  # kept for evaluation, NOT features

VALID_RANGES = {                                 # physical sanity limits for this gauge
    "stage_ft": (0, 80), "discharge_cfs": (0, 2_000_000),
    "day_of_year_sin": (-1, 1), "day_of_year_cos": (-1, 1),
}


def load_split(name):
    df = pd.read_csv(SPLIT_DIR / f"{name}.csv", parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)


def quality_flags(dates):
    """Turn USGS qualifier codes into one readable label per day (info only)."""
    obs = pd.read_csv(OBSERVATIONS, parse_dates=["date"]).set_index("date").reindex(dates)
    codes = obs["stage_ft_qualifiers"].fillna("") + ";" + obs["discharge_cfs_qualifiers"].fillna("")
    flag = np.where(codes.str.contains("P"), "provisional",
                    np.where(codes.str.contains("e"), "estimated", "approved"))
    return pd.Series(flag, index=range(len(dates)))


def fit_cleaning(train):
    """Learn cleaning statistics from the TRAIN part only."""
    medians = train[FEATURES].median()
    return {k: float(v) for k, v in medians.items()}


def apply_cleaning(df, medians):
    """Apply the same cleaning to any part (train, test, or a new prediction request).

    Step 1: fill missing *history* from the river's own most recent known level
            (only past/current values of the same row, so no leakage and rows stay consistent).
    Step 2: anything still missing gets the TRAIN median (safety net for odd new inputs).
    """
    out = df.copy()
    out[MISSING_FLAG] = out[FEATURES].isna().any(axis=1).astype(int)

    # Step 1: history-aware fill (e.g. level 2 days ago unknown -> use level 1 day ago)
    out["stage_lag_1d"] = out["stage_lag_1d"].fillna(out["stage_ft"])
    out["stage_lag_2d"] = out["stage_lag_2d"].fillna(out["stage_lag_1d"])
    out["stage_lag_3d"] = out["stage_lag_3d"].fillna(out["stage_lag_2d"])
    out["stage_lag_7d"] = out["stage_lag_7d"].fillna(out["stage_lag_3d"])
    out["stage_change_1d"] = out["stage_change_1d"].fillna(out["stage_ft"] - out["stage_lag_1d"])
    out["stage_change_3d"] = out["stage_change_3d"].fillna(out["stage_ft"] - out["stage_lag_3d"])
    recent = out[["stage_ft", "stage_lag_1d", "stage_lag_2d"]]
    week = out[["stage_ft", "stage_lag_1d", "stage_lag_2d", "stage_lag_3d", "stage_lag_7d"]]
    out["stage_mean_3d"] = out["stage_mean_3d"].fillna(recent.mean(axis=1))
    out["stage_mean_7d"] = out["stage_mean_7d"].fillna(week.mean(axis=1))
    out["stage_max_7d"] = out["stage_max_7d"].fillna(week.max(axis=1))
    flow = out[["discharge_cfs", "discharge_lag_1d"]].mean(axis=1)
    out["discharge_lag_1d"] = out["discharge_lag_1d"].fillna(out["discharge_cfs"])
    out["discharge_growth_1d"] = out["discharge_growth_1d"].fillna(np.log(out["discharge_cfs"] / out["discharge_lag_1d"]))
    out["discharge_mean_3d"] = out["discharge_mean_3d"].fillna(flow)
    out["discharge_mean_7d"] = out["discharge_mean_7d"].fillna(flow)

    # Step 2: safety net with TRAIN medians
    out[FEATURES] = out[FEATURES].fillna(pd.Series(medians))
    return out


def audit(df, name):
    """Measure quality issues; returns numbers for the report (does not change data)."""
    q1, q3 = df["stage_ft"].quantile([0.25, 0.75])
    upper = q3 + 1.5 * (q3 - q1)
    range_issues = {c: int((~df[c].between(lo, hi) & df[c].notna()).sum())
                    for c, (lo, hi) in VALID_RANGES.items()}
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_dates": int(df["date"].duplicated().sum()),
        "missing_values_per_feature": {c: int(v) for c, v in df[FEATURES].isna().sum().items() if v},
        "rows_with_any_missing_feature": int(df[FEATURES].isna().any(axis=1).sum()),
        "missing_current_stage_or_target": int(df[["stage_ft", TARGET]].isna().any(axis=1).sum()),
        "out_of_range_values": range_issues,
        "stage_iqr_upper_fence_ft": round(float(upper), 2),
        "stage_iqr_flagged_days_kept": int((df["stage_ft"] > upper).sum()),
        "target_counts": {str(k): int(v) for k, v in df[TARGET].value_counts().sort_index().items()},
        "flood_rate": round(float(df[TARGET].mean()), 4),
    }


def check_ready(train, test):
    """Fail loudly if the files are not safe for training."""
    for name, d in [("train", train), ("test", test)]:
        assert not d[MODEL_FEATURES + [TARGET]].isna().any().any(), f"{name}: missing values left"
        assert not any(c in d.columns for c in LEAKY_COLUMNS), f"{name}: future column present"
        assert set(d[TARGET].unique()) == {0, 1}, f"{name}: target must be 0/1 with both classes"
        assert d["date"].is_monotonic_increasing and not d["date"].duplicated().any()
        assert (d["flood_stage_today"] == (d["stage_ft"] >= FLOOD_STAGE_FT).astype(int)).all()
    assert train["date"].max() < test["date"].min(), "train must end before test starts"


def main():
    train_raw, test_raw = load_split("train"), load_split("test")
    before = {"train": audit(train_raw, "train"), "test": audit(test_raw, "test")}

    medians = fit_cleaning(train_raw)                     # TRAIN only
    parts = {}
    for name, raw in [("train", train_raw), ("test", test_raw)]:
        d = apply_cleaning(raw, medians)
        d["quality_flag"] = quality_flags(d["date"]).values
        d[TARGET] = d[TARGET].astype(int)
        d = d.drop(columns=LEAKY_COLUMNS)
        parts[name] = d[INFO_COLUMNS + MODEL_FEATURES + [TARGET]]
    check_ready(parts["train"], parts["test"])

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    for name, d in parts.items():
        d.to_csv(CLEAN_DIR / f"{name}_clean.csv", index=False, date_format="%Y-%m-%d")

    report = {
        "inputs": [str((SPLIT_DIR / f).relative_to(ROOT)) for f in ("train.csv", "test.csv")],
        "outputs": [f"data/clean/{n}_clean.csv" for n in parts],
        "target": TARGET,
        "model_features": MODEL_FEATURES,
        "info_columns_not_features": INFO_COLUMNS,
        "removed_leaky_columns": LEAKY_COLUMNS,
        "train_medians_used_for_filling": medians,
        "audit_before_cleaning": before,
        "after_cleaning": {
            n: {"rows": len(d), "missing_values": int(d.isna().sum().sum()),
                "rows_filled": int(d[MISSING_FLAG].sum()),
                "quality_flag_counts": d["quality_flag"].value_counts().to_dict()}
            for n, d in parts.items()},
        "decisions": [
            "Rows: none removed. 0 duplicates; every row has today's stage and a known label.",
            "Removed stage_in_3_days_ft and target_date: they describe day t+3, the future (target leakage).",
            "Missing past values (mostly the 2006-2009 gauge outage) filled from the river's most "
            "recent known level in the same row (e.g. lag_2d <- lag_1d), then TRAIN median as a "
            "safety net; history_incomplete=1 marks those rows so the model knows they were patched.",
            "Extreme river levels and 7-10 ft daily jumps kept: they match equally large jumps "
            "in discharge, so they are real flood/dam behaviour, not sensor errors.",
            "USGS estimated/provisional readings kept and labelled in quality_flag for error analysis.",
            "No scaling here: StandardScaler is fitted inside each model Pipeline on train only.",
            "Test part is cleaned with train statistics only and must not be used for tuning.",
        ],
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2))
    print(f"clean: train {len(parts['train'])} rows ({report['after_cleaning']['train']['rows_filled']} filled), "
          f"test {len(parts['test'])} rows, 0 missing values")
    return parts


if __name__ == "__main__":
    main()
