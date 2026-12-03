# Baseline report (Week 1 / Class 3)

    **Task:** predict whether tomorrow's mean river level at USGS 03303280 (Ohio River, Cannelton) is >= 42 ft (NOAA minor flood stage).
    **Features (v2_level_trend):** stage_ft, stage_change_1d, day_of_year_cos, day_of_year_sin
    **Train:** 2000-01-02 to 2020-12-30, 7,268 days, 121 flood days (1.7%)
    **Test:** 2021-01-01 to 2025-12-30, 1,806 days, 22 flood days (1.2%), 3 new-flood days
    **Split:** chronological, no shuffling. Scaling is fitted inside the pipeline on train only.

    ## 1. Cross-validation on train (TimeSeriesSplit, 4 folds, pooled)
    | Model | recall | precision | f1 | FN | FP | f1_fold_min | f1_fold_max |
|---|---|---|---|---|---|---|---|
| Majority class | 0.000 | 0.000 | 0.000 | 107 | 0 | 0 | 0 |
| Persistence rule | 0.869 | 0.869 | 0.869 | 14 | 14 | 0.824 | 0.882 |
| Linear trend rule | 0.991 | 0.869 | 0.926 | 1 | 16 | 0.829 | 0.952 |
| Logistic Regression | 1.000 | 0.572 | 0.728 | 0 | 80 | 0.500 | 0.840 |

    Best F1 in cross-validation: **Linear trend rule**.

    ## 2. Final evaluation on test (used once)
    | Model | accuracy | recall | precision | f1 | TP | FN | FP | TN | new_floods_caught | train_f1 |
|---|---|---|---|---|---|---|---|---|---|---|
| Majority class | 0.988 | 0.000 | 0.000 | 0.000 | 0 | 22 | 0 | 1784 | 0 | 0 |
| Persistence rule | 0.997 | 0.864 | 0.864 | 0.864 | 19 | 3 | 3 | 1781 | 0 | 0.860 |
| Linear trend rule | 0.998 | 1.000 | 0.880 | 0.936 | 22 | 0 | 3 | 1781 | 3 | 0.920 |
| Logistic Regression | 0.990 | 1.000 | 0.550 | 0.710 | 22 | 0 | 18 | 1766 | 3 | 0.763 |

    ![confusion matrices](figures/baseline_confusion_matrices_test.png)

    ## 2b. Same fitted models on the training data (fit check)
    | Model | accuracy | recall | precision | f1 | TP | FN | FP | TN |
|---|---|---|---|---|---|---|---|---|
| Majority class | 0.983 | 0.000 | 0.000 | 0.000 | 0 | 121 | 0 | 7147 |
| Persistence rule | 0.995 | 0.860 | 0.860 | 0.860 | 104 | 17 | 17 | 7130 |
| Linear trend rule | 0.997 | 0.992 | 0.857 | 0.920 | 120 | 1 | 20 | 7127 |
| Logistic Regression | 0.990 | 1.000 | 0.617 | 0.763 | 121 | 0 | 75 | 7072 |

    Train and test scores are close for every model, so there is no sign of overfitting.
    ![train confusion matrices](figures/baseline_confusion_matrices_train.png)

    ## 3. Logistic Regression coefficients (scaled features)
    - `stage_ft`: +10.283
- `stage_change_1d`: +1.482
- `day_of_year_cos`: +0.516
- `day_of_year_sin`: +1.264

    ## 4. Interpretation
    - Accuracy is misleading: the majority class scores 98.8% accuracy but catches 0 floods.
    - The linear trend rule is the bar to beat; any ML model in Class 4 must beat its F1 without missing more floods.
    - Logistic Regression (balanced, threshold 0.5) favours recall: it rarely misses a flood but raises more false alarms.
      Next step (Class 4): tune the decision threshold with cross-validation on train, then compare tree models.
    - Limitations: only 22 flood days in the test years from 3 flood episodes, so one day changes recall by ~5%.
    