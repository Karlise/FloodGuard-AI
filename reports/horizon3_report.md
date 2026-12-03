# Flood in 3 days: model report

Target: mean river level on day t+3 >= 42 ft. Train 7228 rows (123 flood), test 1800 rows (22 flood).

**Chosen model:** Logistic Regression | 16 features, threshold 0.9, settings {'C': 0.01}.

## Train cross-validation (used for the choice)
```
                                   accuracy  recall  precision     f1   TP  FN   FP    TN
model                                                                                    
Persistence rule                      0.988   0.670      0.682  0.676   73  36   34  5637
Trend rule (level + 3 x change)       0.972   0.917      0.398  0.556  100   9  151  5520
Logistic Regression | 4 features      0.984   0.927      0.549  0.689  101   8   83  5588
Decision Tree | 4 features            0.988   0.569      0.713  0.633   62  47   25  5646
Random Forest | 4 features            0.933   0.927      0.209  0.341  101   8  382  5289
Gradient Boosting | 4 features        0.961   0.927      0.315  0.470  101   8  220  5451
Logistic Regression | 5 features      0.982   0.908      0.518  0.660   99  10   92  5579
Decision Tree | 5 features            0.988   0.569      0.713  0.633   62  47   25  5646
Random Forest | 5 features            0.942   0.927      0.236  0.376  101   8  327  5344
Gradient Boosting | 5 features        0.949   0.908      0.257  0.401   99  10  286  5385
Logistic Regression | 16 features     0.988   0.908      0.619  0.736   99  10   61  5610
Decision Tree | 16 features           0.985   0.550      0.606  0.577   60  49   39  5632
Random Forest | 16 features           0.942   0.917      0.234  0.372  100   9  328  5343
Gradient Boosting | 16 features       0.987   0.477      0.732  0.578   52  57   19  5652
```

## Test 2021-2025 (used once)
```
                                   accuracy  recall  precision     f1  TP  FN   FP    TN
model                                                                                   
Persistence rule                      0.990   0.591      0.591  0.591  13   9    9  1769
Trend rule (level + 3 x change)       0.969   0.864      0.268  0.409  19   3   52  1726
Logistic Regression | 4 features      0.983   0.864      0.413  0.559  19   3   27  1751
Decision Tree | 4 features            0.987   0.727      0.471  0.571  16   6   18  1760
Random Forest | 4 features            0.934   0.955      0.152  0.262  21   1  117  1661
Gradient Boosting | 4 features        0.946   0.955      0.178  0.300  21   1   97  1681
Logistic Regression | 5 features      0.979   0.864      0.358  0.507  19   3   34  1744
Decision Tree | 5 features            0.987   0.727      0.471  0.571  16   6   18  1760
Random Forest | 5 features            0.952   0.864      0.184  0.304  19   3   84  1694
Gradient Boosting | 5 features        0.937   0.955      0.157  0.269  21   1  113  1665
Logistic Regression | 16 features     0.987   0.818      0.486  0.610  18   4   19  1759
Decision Tree | 16 features           0.981   0.727      0.364  0.485  16   6   28  1750
Random Forest | 16 features           0.951   0.909      0.189  0.312  20   2   86  1692
Gradient Boosting | 16 features       0.990   0.773      0.567  0.654  17   5   13  1765
```

![metrics](figures/horizon3_metrics.png)

![confusion matrices](figures/horizon3_confusion_matrices.png)
