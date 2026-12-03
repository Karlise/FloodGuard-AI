# Model selection report (Week 1 / Class 4)

    Same dataset and features as the baseline: stage_ft, stage_change_1d, day_of_year_cos, day_of_year_sin.
    Train 2000–2020 (7,268 days, 121 flood days) · Test 2021–2025 (1,806 days, 22 flood days).

    **Selection rule (fixed before testing):** highest train-CV F1 among models with train-CV recall ≥ 0.95;
    within 0.01 F1 the simpler model wins. Settings tuned with GridSearchCV + TimeSeriesSplit (4 folds) on train;
    each model's threshold chosen from out-of-fold train predictions.

    ## Chosen model: **Linear trend rule**

    ## 1. Train cross-validation (used for the choice)
    | Model | threshold | accuracy | recall | precision | f1 | FN | FP |
|---|---|---|---|---|---|---|---|
| Persistence rule | – | 0.995 | 0.869 | 0.869 | 0.869 | 14 | 14 |
| **Linear trend rule** | – | 0.997 | 0.991 | 0.869 | 0.926 | 1 | 16 |
| Baseline LR (Class 3) | 0.5 | 0.986 | 1.000 | 0.572 | 0.728 | 0 | 80 |
| Logistic Regression | 0.85 | 0.996 | 0.953 | 0.857 | 0.903 | 5 | 17 |
| Decision Tree | 0.95 | 0.993 | 0.935 | 0.735 | 0.823 | 7 | 36 |
| KNN | 0.05 | 0.982 | 0.981 | 0.507 | 0.669 | 2 | 102 |
| Random Forest | 0.15 | 0.990 | 0.991 | 0.658 | 0.791 | 1 | 55 |
| Gradient Boosting | 0.65 | 0.996 | 0.879 | 0.895 | 0.887 | 13 | 11 |

    ## 2. Test 2021–2025 (evaluated once, after the choice)
    | Model | accuracy | recall | precision | f1 | TP | FN | FP | TN | new_floods_caught |
|---|---|---|---|---|---|---|---|---|---|
| Persistence rule | 0.997 | 0.864 | 0.864 | 0.864 | 19 | 3 | 3 | 1781 | 0 |
| **Linear trend rule** | 0.998 | 1.000 | 0.880 | 0.936 | 22 | 0 | 3 | 1781 | 3 |
| Baseline LR (Class 3) | 0.990 | 1.000 | 0.550 | 0.710 | 22 | 0 | 18 | 1766 | 3 |
| Logistic Regression | 0.998 | 1.000 | 0.846 | 0.917 | 22 | 0 | 4 | 1780 | 3 |
| Decision Tree | 0.996 | 0.864 | 0.792 | 0.826 | 19 | 3 | 5 | 1779 | 0 |
| KNN | 0.987 | 1.000 | 0.478 | 0.647 | 22 | 0 | 24 | 1760 | 3 |
| Random Forest | 0.996 | 1.000 | 0.733 | 0.846 | 22 | 0 | 8 | 1776 | 3 |
| Gradient Boosting | 0.998 | 0.955 | 0.875 | 0.913 | 21 | 1 | 3 | 1781 | 2 |

    ## 3. Train set (fit check)
    | Model | recall | precision | f1 | TP | FN | FP | TN |
|---|---|---|---|---|---|---|---|
| Persistence rule | 0.860 | 0.860 | 0.860 | 104 | 17 | 17 | 7130 |
| **Linear trend rule** | 0.992 | 0.857 | 0.920 | 120 | 1 | 20 | 7127 |
| Baseline LR (Class 3) | 1.000 | 0.617 | 0.763 | 121 | 0 | 75 | 7072 |
| Logistic Regression | 1.000 | 0.864 | 0.927 | 121 | 0 | 19 | 7128 |
| Decision Tree | 0.917 | 0.860 | 0.888 | 111 | 10 | 18 | 7129 |
| KNN | 1.000 | 1.000 | 1.000 | 121 | 0 | 0 | 7147 |
| Random Forest | 1.000 | 0.691 | 0.818 | 121 | 0 | 54 | 7093 |
| Gradient Boosting | 1.000 | 1.000 | 1.000 | 121 | 0 | 0 | 7147 |

    ## 4. Tuned settings
    - **Logistic Regression**: {'model__C': 10}, threshold 0.85
- **Decision Tree**: {'max_depth': 4, 'min_samples_leaf': 20}, threshold 0.95
- **KNN**: {'model__n_neighbors': 15, 'model__weights': 'distance'}, threshold 0.05
- **Random Forest**: {'max_depth': 8, 'min_samples_leaf': 5}, threshold 0.15
- **Gradient Boosting**: {'learning_rate': 0.1, 'max_depth': 5, 'max_iter': 300}, threshold 0.65

    ![metrics](figures/model_selection_metrics.png)
    ![chosen model](figures/model_selection_confusion_matrix_chosen.png)
    