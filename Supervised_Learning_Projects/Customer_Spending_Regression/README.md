# Customer Spending — Regression

## Problem statement
Predict October 2026 net spending in SAR. Six regression algorithms are trained and compared.

## Dataset
- Customer profiles: 420 customers, 11 columns.
- Customer transactions: 4,887 records, 13 columns.
- Linked by `customer_id`; features use June–September 2026 only. October is the target period.

## Workflow
1. EDA and data quality checks.
2. Clean duplicate IDs, date formats, invalid quantities, missing dates and category labels.
3. Build net spending and aggregate 20 historical features; compare the nine core features against the expanded set of 20.
4. Split 80/20 with seed 42; fit preprocessing inside training-only five-fold cross-validation.
5. Tune and compare six regression algorithms.
6. Report held-out metrics and interpretation.

## Results
MAE and RMSE are in SAR. R² is unitless.

| Model | CV RMSE | MAE | RMSE | R² | Negative predictions |
|---|---:|---:|---:|---:|---:|
| Support Vector Regressor | 386.439 | 177.818 | 243.901 | 0.47 | 0.0 |
| Linear Regression | 389.136 | 211.726 | 278.315 | 0.31 | 0.0 |
| Decision Tree | 409.929 | 240.722 | 329.223 | 0.034 | 0.0 |
| Gradient Boosting | 412.711 | 217.265 | 269.033 | 0.355 | 0.0 |
| K-Nearest Neighbors | 414.975 | 203.339 | 266.189 | 0.369 | 0.0 |
| Random Forest | 420.044 | 211.532 | 273.629 | 0.333 | 0.0 |

### Conclusion — Regression
Support Vector Regression (linear kernel, C = 10, epsilon = 100) achieved the lowest cross-validation RMSE (386.44 SAR) and test RMSE (243.90 SAR). Its regularization and epsilon-insensitive loss may help account for variability in customer spending. Compared with Linear Regression, SVR reduced test RMSE by 12.37%. Its MAE was 177.82 SAR and R² was 0.4700. Further improvements would require stronger predictors or a longer transaction history.

## Run locally or on Colab
Install the packages in `requirements.txt`, open `Customer_Spending_Regression.ipynb`, then run all cells. The CSVs are supplied under `data/`; in Colab, they can also be uploaded directly to the session directory.

## Files
- Notebook: complete code, EDA, feature engineering, plots and conclusions.
- `model_results.csv`: evaluation results.
- `best_parameters.csv`: selected hyperparameters and feature counts.
- `data/`: input tables for local reproduction. 

### Limitations
The analysis covers 420 customers and one target month. Customer profile attributes are excluded from model inputs because their observation dates are unspecified. Performance is evaluated on a reused test partition; validation on a new future month would provide a more independent estimate of generalization.
