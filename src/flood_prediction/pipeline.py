"""FloodGuard-AI: run the whole pipeline in order (raw data -> final 3-day model).

    PYTHONPATH=src .venv/bin/python -m flood_prediction.pipeline

1. data             raw USGS download -> 16 features + 3-day label -> data/processed/   (Class 2)
2. split            chronological train 2000-2020 / test 2021-2025 -> data/split/       (Class 2)
3. cleaning         missing values, leakage, quality flags -> data/clean/              (Class 2)
4. features         exploration charts + keep features with |r| <= 0.7 -> data/features/ (Class 2 + 4)
5. baseline         4 baselines with confusion matrices                                 (Class 3)
6. model_selection  baseline vs 3 challengers, save the final model for the web app     (Class 4)
"""
from flood_prediction import baseline, cleaning, data, features, model_selection, split


def main():
    print("1/6 data");            data.prepare()
    print("2/6 split");           split.main()
    print("3/6 cleaning");        cleaning.main()
    print("4/6 features");        f = features.main()
    print("5/6 baseline");        baseline.main()
    print("6/6 model selection"); m = model_selection.main()
    print(f"done - {len(f['features'])} features (|r| <= 0.7) | final model: {m['chosen']}")


if __name__ == "__main__":
    main()
