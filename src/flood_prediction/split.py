"""Step 2 - chronological train / test split (data/split/).

Course rule (Week 1, Class 2): this is a forecasting task, so we never shuffle.
We train on the past and test on the future.

    train : issue dates 2000 .. 2020-12-28  (label day t+3 before 2021-01-01)
    test  : issue dates 2021-01-01 .. 2025-12-28  (kept untouched until final evaluation)

The rows issued on 2020-12-29, 30 and 31 are dropped ("purged") because their labels are
river levels in January 2021, which belong to the test period.

Run:  PYTHONPATH=src .venv/bin/python -m flood_prediction.split
Outputs: data/split/{train.csv,test.csv,split_summary.json}
"""
import json

import pandas as pd

from flood_prediction.config import PROCESSED_DIR, ROOT, SPLIT_DIR, TARGET
from flood_prediction.config import TEST_START as _TEST_START

SOURCE = PROCESSED_DIR / "flood_model_data.csv"
OUT = SPLIT_DIR
TEST_START = pd.Timestamp(_TEST_START)


def main():
    df = pd.read_csv(SOURCE, parse_dates=["date", "target_date"])
    df = df.sort_values("date").reset_index(drop=True)

    train = df[df["target_date"] < TEST_START].copy()  # label must also be in the past
    test = df[df["date"] >= TEST_START].copy()
    purged = df[(df["date"] < TEST_START) & (df["target_date"] >= TEST_START)]

    # Safety checks: no overlap, time order kept, both classes present.
    assert train["date"].max() < test["date"].min()
    assert train["target_date"].max() < test["date"].min()
    assert len(train) + len(test) + len(purged) == len(df)
    for name, part in [("train", train), ("test", test)]:
        assert part[TARGET].nunique() == 2, f"{name} needs both classes"

    OUT.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT / "train.csv", index=False, date_format="%Y-%m-%d")
    test.to_csv(OUT / "test.csv", index=False, date_format="%Y-%m-%d")

    def describe(part):
        new_flood = (part[TARGET] == 1) & (part["flood_stage_today"] == 0)
        return {
            "rows": len(part),
            "share_of_rows": round(len(part) / (len(train) + len(test)), 3),
            "first_date": str(part["date"].min().date()),
            "last_date": str(part["date"].max().date()),
            "flood_days": int(part[TARGET].sum()),
            "flood_rate": round(float(part[TARGET].mean()), 4),
            "new_flood_days": int(new_flood.sum()),
        }

    summary = {
        "source": str(SOURCE.relative_to(ROOT)),
        "method": "chronological split, no shuffling",
        "test_start": str(TEST_START.date()),
        "purged_boundary_rows": purged["date"].dt.strftime("%Y-%m-%d").tolist(),
        "train": describe(train),
        "test": describe(test),
    }
    (OUT / "split_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"split: train {len(train)} rows, test {len(test)} rows, purged {len(purged)}")
    return summary


if __name__ == "__main__":
    main()
