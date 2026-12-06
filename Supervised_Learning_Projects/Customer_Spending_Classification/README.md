# Customer Spending — Classification

## Problem statement
Predict whether October 2026 spending is at least SAR 250. Seven classification algorithms are trained and compared.

## Dataset
- Customer profiles: 420 customers, 11 columns.
- Customer transactions: 4,887 records, 13 columns.
- Linked by `customer_id`; features use June–September 2026 only. October is the target period.

## Workflow
1. EDA and data quality checks.
2. Clean duplicate IDs, date formats, invalid quantities, missing dates and category labels.
3. Build net spending and aggregate 20 historical features; compare the nine core features against the expanded set of 20.
4. Split 80/20 with seed 42; fit preprocessing inside training-only five-fold cross-validation.
5. Tune and compare seven classification algorithms.
6. Report held-out metrics and interpretation.

## Results
Classification scores in the table are percentages; the CSV uses fractions.

| Model | CV Accuracy | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 67.56 | 65.48 | 67.65 | 56.1 | 61.33 | 75.38 |
| K-Nearest Neighbors | 67.55 | 60.71 | 58.7 | 65.85 | 62.07 | 68.52 |
| Random Forest | 67.25 | 69.05 | 69.23 | 65.85 | 67.5 | 75.55 |
| Support Vector Classifier | 66.95 | 63.1 | 61.36 | 65.85 | 63.53 | 69.94 |
| Naive Bayes | 66.66 | 71.43 | 84.0 | 51.22 | 63.64 | 76.46 |
| Gradient Boosting | 66.35 | 69.05 | 69.23 | 65.85 | 67.5 | 74.65 |
| Decision Tree | 65.48 | 67.86 | 69.44 | 60.98 | 64.94 | 69.09 |

### Conclusion — Classification
Logistic Regression achieved the highest mean cross-validation accuracy (67.56%) and was selected as the final classifier. Its regularization setting (C = 0.01) limits model complexity. Test accuracy was 65.48%, with an F1-score of 61.33% and ROC-AUC of 75.38%. Naive Bayes achieved the highest observed test accuracy (71.43%), while Random Forest and Gradient Boosting achieved the highest test F1-score (67.50%). The small validation differences indicate that several classifiers perform similarly.

## Run locally or on Colab
Install the packages in `requirements.txt`, open `Customer_Spending_Classification.ipynb`, then run all cells. The CSVs are supplied under `data/`; in Colab, they can also be uploaded directly to the session directory.

## Files
- Notebook: complete code, EDA, feature engineering, plots and conclusions.
- `model_results.csv`: evaluation results.
- `best_parameters.csv`: selected hyperparameters and feature counts.
- `data/`: input tables for local reproduction. 

### Limitations
The analysis covers 420 customers and one target month. Customer profile attributes are excluded from model inputs because their observation dates are unspecified. Performance is evaluated on a reused test partition; validation on a new future month would provide a more independent estimate of generalization.
