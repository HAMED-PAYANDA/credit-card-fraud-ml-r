# credit-card-fraud-ml-r
Imbalanced binary classification pipeline in R built on the ULB Credit Card Fraud dataset (HarvardX Data Science Capstone), featuring OpenML ingestion, non-linear modeling, and threshold tuning.
([Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data) | [OpenML mirror, ID 1597](https://www.openml.org/search?type=data&sort=runs&id=1597&status=active)).

## Project Overview
This capstone moves beyond standard linear regression to tackle a real-world, severely imbalanced binary classification problem (~0.17% fraudulent transactions across anonymized features). Rather than optimizing misleading raw accuracy, models are trained within leakage-free splits and evaluated against a strict holdout test set using imbalance-aware metrics such as **PR-AUC (AUPRC)**, **Recall**, **Precision**, and **F1-score**.

## Key Components
- **Reproducible Data Pipeline:** Fetches and caches the dataset automatically via the OpenML mirror (no Kaggle API credentials required) and constructs stratified train/validation/test splits.
- **Exploratory Data Analysis:** Examines class imbalance, transaction amount/time distributions, skewness, and feature separability across fraudulent and genuine classes.
- **Iterative Non-Linear Modeling:** Benchmarks baseline classifiers against tree-based ensembles, boosted models, and anomaly-detection methods while handling imbalance strictly inside training folds.
- **Threshold Tuning & Reporting:** Calibrates decision thresholds for precision-recall and cost trade-offs, packaged with standalone R scripts and a reproducible R Markdown / PDF report.
- 
