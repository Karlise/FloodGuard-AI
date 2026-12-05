# FloodGuard-AI: final model comparison (Class 4)

Train 7,228 days (123 flood) · Test 1,800 days (22 flood) · 6 features for the ML models; the linear trend rule uses level and 1-day change.
Main metric **F2** (recall counts twice as much as precision).

**Decision:** Logistic Regression. no challenger beat the baseline's train-CV F2 (0.814) by more than 0.01, so the baseline is kept.

## Train cross-validation (used to decide)
```
                     accuracy  precision  recall     f1     f2     TP    FN     FP      TN
Logistic Regression     0.988      0.623   0.881  0.730  0.814   96.0  13.0   58.0  5613.0
Random Forest           0.955      0.278   0.881  0.423  0.615   96.0  13.0  249.0  5422.0
Gradient Boosting       0.978      0.447   0.771  0.566  0.673   84.0  25.0  104.0  5567.0
Linear trend rule       0.972      0.398   0.917  0.556  0.728  100.0   9.0  151.0  5520.0
```

## Train set (fit check)
```
                     accuracy  precision  recall     f1     f2     TP    FN     FP      TN
Logistic Regression     0.988      0.588   0.894  0.710  0.810  110.0  13.0   77.0  7028.0
Random Forest           0.958      0.289   1.000  0.449  0.671  123.0   0.0  302.0  6803.0
Gradient Boosting       0.972      0.382   1.000  0.553  0.756  123.0   0.0  199.0  6906.0
Linear trend rule       0.973      0.375   0.911  0.531  0.708  112.0  11.0  187.0  6918.0
```

## Test 2021–2025 (used once)
```
                     accuracy  precision  recall     f1     f2    TP   FN    FP      TN
Logistic Regression     0.986      0.463   0.864  0.603  0.736  19.0  3.0  22.0  1756.0
Random Forest           0.953      0.200   0.955  0.331  0.544  21.0  1.0  84.0  1694.0
Gradient Boosting       0.963      0.232   0.864  0.365  0.559  19.0  3.0  63.0  1715.0
Linear trend rule       0.969      0.268   0.864  0.409  0.597  19.0  3.0  52.0  1726.0
```

## Lead time on the real floods of 2021–2025 (chosen model)
```
flood_start  flood_end  flood_days  peak_ft  flood_days_warned first_warning_issued  days_of_notice_before_start
 2021-03-03 2021-03-09           7     46.0                  6           2021-03-01                            2
 2025-02-18 2025-02-23           6     46.1                  5           2025-02-16                            2
 2025-04-06 2025-04-14           9     51.0                  8           2025-04-04                            2
```

## The web app's safety rule
If the last reading is already at or above 42 ft the app always warns (the river is flooding now). Model + rule on test 2021–2025: precision 0.442, recall 0.864, f1 0.585, f2 0.725, false alarms 24, missed 3.

## Settings
- **Logistic Regression**: {'C': 0.1}, threshold 0.92
- **Random Forest**: {'max_depth': 8, 'min_samples_leaf': 5}, threshold 0.1
- **Gradient Boosting**: {'learning_rate': 0.1, 'max_depth': 3, 'max_iter': 100}, threshold 0.14
- **Linear trend rule**: {'rule': 'stage_ft + 3 x stage_change_1d >= 42 ft'}, threshold None

![metrics](figures/model_selection_metrics.png)

![confusion matrices](figures/model_selection_confusion_matrices.png)
