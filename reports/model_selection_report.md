# FloodGuard-AI: final model comparison (Class 4)

Train 7,228 days (123 flood) · Test 1,800 days (22 flood) · 5 features for the ML models; the linear trend rule uses level and 1-day change.
Main metric **F2** (recall counts twice as much as precision).

**Decision:** Logistic Regression. no challenger beat the baseline's train-CV F2 (0.812) by more than 0.01, so the baseline is kept.

## Train cross-validation (used to decide)
```
                     accuracy  precision  recall     f1     f2     TP    FN     FP      TN
Logistic Regression     0.988      0.619   0.881  0.727  0.812   96.0  13.0   59.0  5612.0
Random Forest           0.959      0.304   0.908  0.455  0.650   99.0  10.0  227.0  5444.0
Gradient Boosting       0.980      0.480   0.780  0.594  0.693   85.0  24.0   92.0  5579.0
Linear trend rule       0.972      0.398   0.917  0.556  0.728  100.0   9.0  151.0  5520.0
```

## Train set (fit check)
```
                     accuracy  precision  recall     f1     f2     TP    FN     FP      TN
Logistic Regression     0.988      0.588   0.894  0.710  0.810  110.0  13.0   77.0  7028.0
Random Forest           0.968      0.350   1.000  0.519  0.730  123.0   0.0  228.0  6877.0
Gradient Boosting       0.975      0.401   1.000  0.572  0.770  123.0   0.0  184.0  6921.0
Linear trend rule       0.973      0.375   0.911  0.531  0.708  112.0  11.0  187.0  6918.0
```

## Test 2021–2025 (used once)
```
                     accuracy  precision  recall     f1     f2    TP   FN    FP      TN
Logistic Regression     0.986      0.452   0.864  0.594  0.731  19.0  3.0  23.0  1755.0
Random Forest           0.952      0.186   0.864  0.306  0.500  19.0  3.0  83.0  1695.0
Gradient Boosting       0.963      0.229   0.864  0.362  0.556  19.0  3.0  64.0  1714.0
Linear trend rule       0.969      0.268   0.864  0.409  0.597  19.0  3.0  52.0  1726.0
```

## Lead time on the real floods of 2021–2025 (chosen model)
```
flood_start  flood_end  flood_days  peak_ft  flood_days_warned first_warning_issued  days_of_notice_before_start
 2021-03-03 2021-03-09           7     46.0                  6           2021-03-01                            2
 2025-02-18 2025-02-23           6     46.1                  5           2025-02-16                            2
 2025-04-06 2025-04-14           9     51.0                  8           2025-04-04                            2
```

## Settings
- **Logistic Regression**: {'C': 0.1}, threshold 0.92
- **Random Forest**: {'max_depth': None, 'min_samples_leaf': 5}, threshold 0.08
- **Gradient Boosting**: {'learning_rate': 0.1, 'max_depth': 2, 'max_iter': 100}, threshold 0.4
- **Linear trend rule**: {'rule': 'stage_ft + 3 x stage_change_1d >= 42 ft'}, threshold None

![metrics](figures/model_selection_metrics.png)

![confusion matrices](figures/model_selection_confusion_matrices.png)
