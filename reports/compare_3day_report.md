# Flood in 3 days: final model comparison (4 models)

Train 7228 days (123 flood) · Test 1800 days (22 flood) · 16 features for the ML models; the linear trend rule uses level and 1-day change.

**Decision:** Logistic Regression. no challenger beat the baseline by more than 0.01 F1 with recall >= 0.90 in train CV -> keep the baseline.

## Train cross-validation (used to decide)
```
                     accuracy  recall  precision     f1   TP  FN   FP    TN
model                                                                      
Logistic Regression     0.988   0.908      0.619  0.736   99  10   61  5610
Random Forest           0.942   0.917      0.234  0.372  100   9  328  5343
Gradient Boosting       0.987   0.477      0.732  0.578   52  57   19  5652
Linear trend rule       0.972   0.917      0.398  0.556  100   9  151  5520
```

## Train set (fit check)
```
                     accuracy  recall  precision     f1   TP  FN   FP    TN
model                                                                      
Logistic Regression     0.988   0.919      0.585  0.715  113  10   80  7025
Random Forest           0.960   1.000      0.300  0.462  123   0  287  6818
Gradient Boosting       0.994   0.943      0.773  0.850  116   7   34  7071
Linear trend rule       0.973   0.911      0.375  0.531  112  11  187  6918
```

## Test 2021–2025 (used once)
```
                     accuracy  recall  precision     f1  TP  FN  FP    TN
model                                                                    
Logistic Regression     0.987   0.818      0.486  0.610  18   4  19  1759
Random Forest           0.951   0.909      0.189  0.312  20   2  86  1692
Gradient Boosting       0.990   0.773      0.567  0.654  17   5  13  1765
Linear trend rule       0.969   0.864      0.268  0.409  19   3  52  1726
```

## Settings
- **Logistic Regression**: {'C': 0.01}, threshold 0.9
- **Random Forest**: {'max_depth': None, 'min_samples_leaf': 5}, threshold 0.04
- **Gradient Boosting**: {'learning_rate': 0.03, 'max_depth': 2, 'max_iter': 300}, threshold 0.9
- **Linear trend rule**: {'rule': 'stage_ft + 3 x stage_change_1d >= 42 ft'}, threshold None

![metrics](figures/compare_3day_metrics.png)

![confusion matrices](figures/compare_3day_confusion_matrices.png)
