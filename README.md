
# 🛡️ Credit Card Fraud Detection Under Severe Class Imbalance

[![HarvardX](https://img.shields.io/badge/HarvardX-PH125.9x%20Data%20Science%20Capstone-A51C30?style=flat&logo=edx&logoColor=white)](https://www.edx.org/certificates/professional-certificate/harvardx-data-science)
[![R Fraud Detection CI](https://github.com/HAMED-PAYANDA/credit-card-fraud-ml-r/actions/workflows/r-ci.yml/badge.svg)](https://github.com/HAMED-PAYANDA/credit-card-fraud-ml-r/actions/workflows/r-ci.yml)
![Capstone Project](https://img.shields.io/badge/PH125.9x-Capstone_Project-A51C30?style=flat)
![Capstone Project](https://img.shields.io/badge/Project-Capstone_Project-0466C8?style=flat)
![R Version](https://img.shields.io/badge/R-4.6.2-276DC3?style=flat&logo=r&logoColor=white)
![Tidyverse](https://img.shields.io/badge/Tidyverse-2.0.0-1A162D?style=flat&logo=tidyverse&logoColor=white)
![ggplot2](https://img.shields.io/badge/Visualization-ggplot2_4.0.5-276DC3?style=flat&logo=r&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost_(hist)-0f62fe?style=flat)
![ranger](https://img.shields.io/badge/Ensemble-ranger_Random_Forest-0466C8?style=flat)
![isotree](https://img.shields.io/badge/Anomaly-Isolation_Forest-6B46C1?style=flat)
![caret](https://img.shields.io/badge/ML-caret-013243?style=flat)
![Dataset](https://img.shields.io/badge/Dataset-ULB_%2F_OpenML_1597-ff69b4?style=flat)
![R Markdown](https://img.shields.io/badge/Report-R_Markdown_%2F_LaTeX-008080?style=flat&logo=latex&logoColor=white)
![Hold-Out PR-AUC](https://img.shields.io/badge/Hold--Out_PR--AUC-0.7963-brightgreen?style=flat)
![Hold-Out ROC-AUC](https://img.shields.io/badge/Hold--Out_ROC--AUC-0.9689-brightgreen?style=flat)
![Hold-Out F1](https://img.shields.io/badge/Hold--Out_F1-0.847-success?style=flat)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Status](https://img.shields.io/badge/Status-Completed-success?style=flat)

## Overview

This project builds a reproducible, leakage-free **Credit Card Fraud Detection** pipeline in **R** using the **ULB Machine Learning Group dataset** ([Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data) | [OpenML mirror, ID 1597](https://www.openml.org/search?type=data&sort=runs&id=1597&status=active)). Developed for the **HarvardX PH125.9x Data Science Capstone**, the workflow tackles extreme class imbalance (**0.167% fraud** after removing 1,081 exact duplicates) by moving beyond standard linear regression to benchmark **five models across four distinct ML paradigms**—Logistic Regression, Unsupervised Isolation Forest, Unweighted & Class-Weighted Random Forests (`ranger`), and Tuned Gradient Boosted Trees (`xgboost`). Optimizing for **PR-AUC (AUPRC)** and calibrating decision thresholds strictly on validation data, the final refitted **XGBoost** model achieves **`0.7963` PR-AUC**, **`0.9689` ROC-AUC**, **`96.0%` precision**, and **`0.847` F1** (`0.005%` false positive rate) on the locked hold-out test set.

---

## 📊 Model Performance & Results

### Internal Validation Benchmark (`56,746` rows, `95` frauds)

| Model | Threshold | PR-AUC | ROC-AUC | Precision | Recall | F1 | TP / FP / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Logistic Regression (GLM)** | `0.50` | `0.7119` | `0.9790` | `0.833` | `0.526` | `0.645` | `50 / 10 / 45` |
| **2. Isolation Forest (Unsupervised)** | `0.61` | `0.2252` | `0.9530` | `0.242` | `0.242` | `0.242` | `23 / 72 / 72` |
| **3. Random Forest (Unweighted)** | `0.50` | `0.8408` | `0.9600` | `0.889` | `0.758` | `0.818` | `72 / 9 / 23` |
| **4. Random Forest (Class-Weighted 25:1)** | `0.50` | `0.8407` | `0.9600` | `0.901` | `0.768` | `0.830` | `73 / 8 / 22` |
| **5. Tuned XGBoost (`depth=4, spw=1.0`)** | **`0.50`** | **`0.8546`** | **`0.9850`** | **`0.894`** | **`0.800`** | **`0.844`** | **`76 / 9 / 19`** |

### Final Locked Hold-Out Evaluation (`56,746` rows, `95` frauds)

| Operating Point (Frozen from Validation) | Threshold | PR-AUC | ROC-AUC | Precision | Recall | F1 | TP / FP / FN | Cost (10:1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Final XGBoost (Default)** | `0.50` | `0.7963` | `0.9689` | `0.960` | `0.758` | `0.847` | `72 / 3 / 23` | `233` |
| **Final XGBoost (Val F1-Optimal)** | **`0.48`** | **`0.7963`** | **`0.9689`** | **`0.960`** | **`0.758`** | **`0.847`** | **`72 / 3 / 23`** | **`233`** |
| **Final XGBoost (Val Cost-Optimal 10:1)** | `0.07` | `0.7963` | `0.9689` | `0.789` | `0.789` | `0.789` | `75 / 20 / 20` | **`220`** |

---

## 🖼️ Visual Proof & Diagnostic Charts

### 1. End-to-End RStudio Pipeline, PDF Compilation & Validation PR Curves
*RStudio session showing successful LaTeX PDF compilation (`credit_card_fraud_report.pdf`) alongside multi-model Validation Precision-Recall curves (Tuned XGBoost `PR-AUC = 0.855` vs. Isolation Forest `0.225`).*

![RStudio Pipeline and Validation PR Curves](demo1.png)

### 2. Leakage-Free EDA: Top 6 PCA Feature Separability (Training Set)
*Density distributions for `V17`, `V14`, `V12`, `V10`, `V16`, and `V3` illustrating heavy left-tail fraud shifts and non-linear overlap motivating tree ensembles.*

![Top 6 PCA Feature Separability](demo2.png)

### 3. Validation Threshold Calibration (F1-Optimal vs. 10:1 Cost-Optimal)
*Precision, Recall, and F1 sweep on `val_set` locking in the F1-optimal cutoff (`0.48`, dashed blue) and the 10:1 cost-sensitive cutoff (`0.07`, dotted red) prior to hold-out testing.*

![XGBoost Threshold Trade-Off Curve](demo3.png)

### 4. Final Hold-Out Model Feature Importance (XGBoost Gain)
*Top 15 predictors ranked by relative split gain on the refitted 80% `dev_set` model, led by `V14`, `V10`, `V12`, `V17`, and the engineered `log_amount` feature.*

![Top 15 XGBoost Features by Gain](demo4.png)

---

## 🏗️ Architecture & Modeling Pipeline

```mermaid
graph TD
    A["ULB Dataset (OpenML ID 1597)<br/>284,807 Rows | 492 Frauds"] -->|Deduplicate First<br/>-1,081 Duplicates| B["Clean Unique Transactions<br/>283,726 Rows | 473 Frauds (0.167%)"]
    B -->|Per-Row Features| C["log1p(Amount) & 24h Cycle<br/>30 Total Predictors"]
    C -->|Stratified 60/20/20 Split| D["train_set (60%) & val_set (20%)<br/>Leakage-Free EDA & Tuning"]
    C -->|Strictly Locked 20%| E["final test_set<br/>56,746 Rows | 95 Frauds"]
    D -->|Benchmark 5 Models| F["GLM | Isolation Forest<br/>Ranger RF | Tuned XGBoost"]
    F -->|Freeze Hyperparams & Thresholds| G["Refit Winning XGBoost<br/>Full 80% dev_set (nrounds=157)"]
    G -->|Single Final Evaluation| H["Hold-Out PR-AUC: 0.7963<br/>ROC-AUC: 0.9689 | F1: 0.847"]
    E --> H

    classDef data fill:#276DC3,stroke:#333,stroke-width:2px,color:#fff;
    classDef locked fill:#A51C30,stroke:#333,stroke-width:2px,color:#fff;
    classDef model fill:#0f62fe,stroke:#333,stroke-width:2px,color:#fff;
    classDef result fill:#2ea44f,stroke:#333,stroke-width:2px,color:#fff;

    class A,B,C,D data;
    class E locked;
    class F,G model;
    class H result;
```

---

## ✨ Key Features

1. **Zero-Credential Auto-Download:** Fetches and caches the official ULB dataset automatically from OpenML ID 1597 via relative paths—no Kaggle API keys required.
2. **Pre-Split Deduplication:** Identifies and removes `1,081` exact duplicate rows (`19` fraudulent) *before* partitioning to prevent cross-split memorization leakage.
3. **Strict 60/20/20 Isolation:** Confines all EDA, feature correlation analysis, class weighting, hyperparameter grid search, and threshold sweeps exclusively to `train_set` and `val_set`.
4. **Four ML Paradigms Benchmarked:** Compares linear classification (`glm`), unsupervised anomaly detection (`isotree`), bagging ensembles (`ranger`), and histogram gradient boosting (`xgboost`).
5. **Empirical Proof of the ROC-AUC Illusion:** Demonstrates how Isolation Forest attains `0.953` ROC-AUC yet only `0.225` PR-AUC, proving why PR-AUC is essential under extreme imbalance.
6. **Decoupled Probability Calibration & Cost Thresholding:** Shows unweighted XGBoost (`scale_pos_weight = 1.0`) preserves better probability calibration than aggressive class weights, enabling clean two-tier thresholding (`t = 0.48` auto-block at `96.0%` precision; `t = 0.07` step-up alert lowering 10:1 cost).
7. **Automated CI/CD:** GitHub Actions (`r-ci.yml`) validates required deliverables, syntax-checks both `.R` and `.Rmd` files, and runs unit tests on every push.

---

## 🧰 Core Tech Stack

| Category | Technology / Tool | Version |
| :--- | :--- | :--- |
| **Language** | R | `4.6.2` |
| **Data Wrangling & Viz** | `tidyverse`, `data.table`, `ggplot2`, `scales`, `gridExtra` | `tidyverse 2.0.0`, `data.table 1.18.6` |
| **Splitting & Imbalance Metrics** | `caret`, `PRROC` | CRAN Latest |
| **Machine Learning Models** | `xgboost`, `ranger`, `isotree`, `stats::glm` | CRAN Latest |
| **Reporting & Typesetting** | `rmarkdown`, `knitr`, `kableExtra`, LaTeX (`pdflatex`) | CRAN Latest |
| **DevOps & CI/CD** | GitHub Actions (`r-ci.yml`) | — |

---

## 📂 Repository Structure

```text
.
├── .github/
│   └── workflows/
│       └── r-ci.yml                   # GitHub Actions CI/CD Pipeline
├── .gitignore                         # Excludes raw OpenML CSV/ARFF (~144 MB), .rds & logs
├── Capstone Project.Rproj             # RStudio Project configuration file
├── LICENSE                            # MIT License
├── README.md                          # Project documentation, metrics & visual proof
├── credit_card_fraud.R                # End-to-end R script: download, EDA, 5 models & hold-out eval
├── credit_card_fraud_report.Rmd       # R Markdown source for the capstone report
├── credit_card_fraud_report.pdf       # Knitted 10-page PDF capstone report
├── demo1.png                          # RStudio execution, PDF knit & validation PR curves
├── demo2.png                          # Top 6 PCA feature separability (training EDA)
├── demo3.png                          # XGBoost threshold calibration trade-off curve
└── demo4.png                          # Final XGBoost top-15 feature importance by gain
```

*(Note: Raw OpenML `.arff`/`.csv` files (~144 MB) and local `.rds` caches are intentionally excluded via `.gitignore`; running `credit_card_fraud.R` downloads and reconstructs them automatically.)*

---

## 💻 Local Setup & Execution

1. **Clone the repository**
```bash
git clone [https://github.com/HAMED-PAYANDA/credit-card-fraud-ml-r.git](https://github.com/HAMED-PAYANDA/credit-card-fraud-ml-r.git)
cd credit-card-fraud-ml-r
```

2. **Open the project in RStudio**
Double-click `Capstone Project.Rproj` so RStudio sets the working directory automatically.

3. **Run the complete end-to-end modeling pipeline**
All missing CRAN packages and the OpenML dataset are installed and downloaded automatically:
```r
source("credit_card_fraud.R")
```

4. **Knit the PDF report (optional)**
Open `credit_card_fraud_report.Rmd` in RStudio and click **Knit** (requires `rmarkdown`, `knitr`, `kableExtra`, `gridExtra`, and a LaTeX distribution such as MacTeX or `tinytex`):
```r
rmarkdown::render("credit_card_fraud_report.Rmd", output_format = "pdf_document")
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Hamed Payanda**
- **GitHub:** [@HAMED-PAYANDA](https://github.com/HAMED-PAYANDA)
- Developed in fulfillment of the Capstone Project requirement for the **HarvardX Data Science Professional Certificate (`PH125.9x`)**.
