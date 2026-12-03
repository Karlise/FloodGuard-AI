"""Run the whole pipeline in order (raw data -> final model).

    PYTHONPATH=src .venv/bin/python -m flood_prediction.pipeline

1. data              raw USGS download -> data/processed/          (Class 2)
2. split             chronological train / test -> data/split/      (Class 2)
3. cleaning          missing values, leakage, flags -> data/clean/  (Class 2)
4. feature_selection |r| < 0.5 feature sets -> data/features/       (Class 4)
5. baseline          4 baselines, confusion matrices                (Class 3)
6. model_selection   tune + compare models, save the API model      (Class 4)
7. logistic_v3       Logistic Regression on 5 features (|r| <= 0.79) (Class 4 experiment)
8. horizon3          predict a flood 3 days ahead (exploration)     (extension)
9. compare_3day      FINAL 3-day model: baseline vs 3 challengers (incl. linear trend)
"""
from flood_prediction import (baseline, cleaning, compare_3day, data, feature_selection, horizon3, logistic_v3,
                              model_selection, split)


def main():
    print("1/9 data");              data.prepare()
    print("2/9 split");             split.main()
    print("3/9 cleaning");          cleaning.main()
    print("4/9 feature selection"); feature_selection.main()
    print("5/9 baseline");          baseline.main()
    print("6/9 model selection");   result = model_selection.main()
    print("7/9 logistic v3");       logistic_v3.main()
    print("8/9 3-day horizon");     horizon3.main()
    print("9/9 3-day final");       h3 = compare_3day.main()
    print(f"done - 1-day: chosen {result['chosen']}, API model {result['best_ml']} | 3-day final: {h3['chosen']}")


if __name__ == "__main__":
    main()
