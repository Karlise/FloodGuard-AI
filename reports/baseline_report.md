# Baselines: flood in 3 days (Class 3)

Task: will the mean river level at Cannelton be >= 42 ft in 3 days? Features: 6 (chosen in step 4). Train 7,228 days (123 flood), test 1,800 days (22 flood).

Main metric **F2**: recall counts twice as much as precision, because a missed flood costs more than a false alarm. Accuracy is misleading here: always saying 'no flood' is right 98.8% of the time but catches no flood.

## Train cross-validation
```
                     accuracy  precision  recall     f1     f2     TP     FN     FP      TN
Majority class          0.981      0.000   0.000  0.000  0.000    0.0  109.0    0.0  5671.0
Persistence rule        0.988      0.682   0.670  0.676  0.672   73.0   36.0   34.0  5637.0
Linear trend rule       0.972      0.398   0.917  0.556  0.728  100.0    9.0  151.0  5520.0
Logistic Regression     0.955      0.292   0.963  0.448  0.660  105.0    4.0  255.0  5416.0
```

Best baseline by CV F2: **Linear trend rule**.

## Train set (fit check)
```
                     accuracy  precision  recall     f1     f2     TP     FN     FP      TN
Majority class          0.983      0.000   0.000  0.000  0.000    0.0  123.0    0.0  7105.0
Persistence rule        0.988      0.645   0.634  0.639  0.636   78.0   45.0   43.0  7062.0
Linear trend rule       0.973      0.375   0.911  0.531  0.708  112.0   11.0  187.0  6918.0
Logistic Regression     0.957      0.278   0.959  0.431  0.644  118.0    5.0  306.0  6799.0
```

## Test 2021–2025
```
                     accuracy  precision  recall     f1     f2    TP    FN    FP      TN
Majority class          0.988      0.000   0.000  0.000  0.000   0.0  22.0   0.0  1778.0
Persistence rule        0.990      0.591   0.591  0.591  0.591  13.0   9.0   9.0  1769.0
Linear trend rule       0.969      0.268   0.864  0.409  0.597  19.0   3.0  52.0  1726.0
Logistic Regression     0.952      0.192   0.909  0.317  0.521  20.0   2.0  84.0  1694.0
```

![metrics](figures/baseline_metrics.png)

![confusion matrices](figures/baseline_confusion_matrices.png)
