"""Step 1 - raw USGS data -> daily table + 17 engineered features + 3-day label (data/processed/).

Keeps the raw download unchanged, audits it, and builds features that only use day t and
earlier (no future values). The label is the river level 3 days later (day t+3) >= 42 ft.
Run:  PYTHONPATH=src .venv/bin/python -m flood_prediction.data
"""
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from urllib.request import urlopen

import numpy as np
import pandas as pd

from .config import (RAW_DIR, RAW_FILE, PROCESSED_DIR, REPORTS_DIR, DATA_URL, START, END, SITE,
                     FEATURES, TARGET, FLOOD_STAGE_FT, HORIZON, FUTURE_STAGE)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def download():
    """Cache raw JSON unchanged; re-runs do not overwrite the archived snapshot."""
    if not RAW_FILE.exists():
        RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(DATA_URL, timeout=180) as response:
            payload = response.read()
        obj = json.loads(payload)
        if not obj.get("value", {}).get("timeSeries"):
            raise ValueError("USGS returned no time series")
        RAW_FILE.write_bytes(payload)
    metadata = RAW_DIR / "provenance.json"
    if not metadata.exists():
        write_json(metadata, {
            "source": "U.S. Geological Survey, National Water Information System",
            "station": SITE, "url": DATA_URL,
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "sha256": hashlib.sha256(RAW_FILE.read_bytes()).hexdigest(),
            "license": "USGS-produced data: U.S. public domain; credit USGS",
            "license_url": "https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits",
            "flood_stage_ft": FLOOD_STAGE_FT,
            "threshold_source": "https://api.water.noaa.gov/nwps/v1/gauges/cnni3",
            "historical_threshold_reference": "https://www.weather.gov/media/pub/pdf/sdata/051996.pdf",
        })


def parse_raw(payload):
    records = []
    expected = {"00060": "discharge_cfs", "00065": "stage_ft"}
    for series in payload["value"]["timeSeries"]:
        code = series["variable"]["variableCode"][0]["value"]
        if code not in expected or not series["name"].endswith(":00003"):
            continue
        if series["sourceInfo"]["siteCode"][0]["value"] != SITE:
            raise ValueError("Unexpected station in input")
        sentinel = float(series["variable"]["noDataValue"])
        for block in series["values"]:
            for row in block["value"]:
                records.append({"date": row["dateTime"][:10], "variable": expected[code],
                                "value": row["value"], "qualifiers": ";".join(row["qualifiers"]),
                                "no_data_value": sentinel})
    raw = pd.DataFrame(records)
    if raw.empty or set(raw.variable) != set(expected.values()):
        raise ValueError("Both daily stage and discharge are required")
    exact = int(raw.duplicated().sum())
    raw = raw.drop_duplicates()
    if raw.duplicated(["date", "variable"]).any():
        raise ValueError("Conflicting station-date-variable observations require review")
    raw["numeric"] = pd.to_numeric(raw.value, errors="coerce")
    invalid = (~np.isfinite(raw.numeric) | (raw.numeric == raw.no_data_value)
               | ((raw.variable == "discharge_cfs") & (raw.numeric < 0)))
    raw.loc[invalid, "numeric"] = np.nan
    # Negative gauge heights may be valid; genuine high flood measurements are retained.
    daily = raw.pivot(index="date", columns="variable", values="numeric")
    qualifiers = raw.pivot(index="date", columns="variable", values="qualifiers")
    qualifiers.columns = [c + "_qualifiers" for c in qualifiers.columns]
    daily = daily.join(qualifiers)
    daily.index = pd.to_datetime(daily.index)
    missing_calendar_days = len(pd.date_range(START, END).difference(daily.index))
    daily = daily.reindex(pd.date_range(START, END, name="date"))
    daily.columns.name = None
    audit = {
        "raw_measurement_rows": len(records), "exact_duplicate_measurements_removed": exact,
        "invalid_values_set_missing": int(invalid.sum()),
        "calendar_days_inserted": missing_calendar_days, "calendar_rows": len(daily),
        "raw_observations_by_variable": raw.groupby("variable").size().to_dict(),
        "qualifier_counts": {k: dict(Counter(g.qualifiers)) for k, g in raw.groupby("variable")},
        "missing_values": daily[["stage_ft", "discharge_cfs"]].isna().sum().to_dict(),
        "missing_percent": (100*daily[["stage_ft", "discharge_cfs"]].isna().mean()).to_dict(),
        "observed_ranges": {c: {"min": float(daily[c].min()), "max": float(daily[c].max())}
                            for c in ["stage_ft", "discharge_cfs"]},
        "outlier_policy": "Retain all finite stage values and nonnegative discharge except source no-data sentinel; extremes can be floods.",
        "qualifier_policy": "Retain A (approved), P (provisional), and estimated values; preserve qualifiers for auditing.",
        "missing_policy": "No interpolation. Keep calendar gaps. Require current/prior-day stage and an observed level on day t+3 (the label); other feature gaps use train-only median imputation.",
    }
    return daily, audit


def make_features(daily):
    """Row t is issued after station day t ends. Features use days t-7..t only; the label uses day t+3."""
    if not isinstance(daily.index, pd.DatetimeIndex) or not daily.index.is_unique:
        raise ValueError("Expected unique daily DatetimeIndex")
    if not daily.index.equals(pd.date_range(daily.index.min(), daily.index.max(), name=daily.index.name)):
        raise ValueError("Reindex to a complete daily calendar before creating lags")
    out = daily[["stage_ft", "discharge_cfs"]].copy()
    for lag in [1, 2, 3, 7]:
        out[f"stage_lag_{lag}d"] = daily.stage_ft.shift(lag)
    out["discharge_lag_1d"] = daily.discharge_cfs.shift(1)
    out["stage_change_1d"] = daily.stage_ft.diff(1)
    out["stage_change_3d"] = daily.stage_ft.diff(3)
    for window in [3, 7]:
        out[f"stage_mean_{window}d"] = daily.stage_ft.rolling(window).mean()
        out[f"discharge_mean_{window}d"] = daily.discharge_cfs.rolling(window).mean()
    out["stage_max_7d"] = daily.stage_ft.rolling(7).max()
    # how fast the flow is growing: ln(flow today / flow yesterday), about the % change (0.10 = +10%)
    out["discharge_growth_1d"] = np.log(daily.discharge_cfs / daily.discharge_cfs.shift(1))
    angle = 2*np.pi*(daily.index.dayofyear - 1)/365.25
    out["day_of_year_sin"], out["day_of_year_cos"] = np.sin(angle), np.cos(angle)
    # label: river level on day t+3 (HORIZON days later). Unknown future level -> no label, not "no flood".
    out["target_date"] = out.index + pd.Timedelta(days=HORIZON)
    out[FUTURE_STAGE] = daily.stage_ft.shift(-HORIZON)
    out[TARGET] = (out[FUTURE_STAGE] >= FLOOD_STAGE_FT).astype("Int64")
    out.loc[out[FUTURE_STAGE].isna(), TARGET] = pd.NA
    out["flood_stage_today"] = (out.stage_ft >= FLOOD_STAGE_FT).astype(int)
    return out


def prepare():
    """Download (once), audit and build data/processed/{daily_observations,flood_model_data}.csv."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True); REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    download()
    metadata = json.loads((RAW_DIR / "provenance.json").read_text())
    if hashlib.sha256(RAW_FILE.read_bytes()).hexdigest() != metadata["sha256"]:
        raise ValueError("Raw data checksum differs from saved provenance")
    daily, audit = parse_raw(json.loads(RAW_FILE.read_text()))
    daily.to_csv(PROCESSED_DIR / "daily_observations.csv", index_label="date")
    frame = make_features(daily)
    usable = frame.dropna(subset=["stage_ft", "stage_lag_1d", TARGET]).copy()
    usable[TARGET] = usable[TARGET].astype(int)
    usable.to_csv(PROCESSED_DIR / "flood_model_data.csv", index_label="date")
    audit["model_rows"] = len(usable)
    audit["excluded_missing_core_or_target"] = len(frame) - len(usable)
    audit["features"] = FEATURES
    write_json(REPORTS_DIR / "data_quality.json", audit)
    print(f"processed: {len(daily)} days -> {len(usable)} model rows ({int(usable[TARGET].sum())} flood days)")
    return daily, usable, audit


if __name__ == "__main__":
    prepare()
