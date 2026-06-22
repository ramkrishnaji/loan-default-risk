# Loan Default Risk Prediction using Machine Learning

## Project Overview

Financial institutions face significant losses due to loan defaults. The objective of this project is to predict whether a borrower is likely to default on a loan using historical Lending Club loan data.

The project follows a complete data science workflow:

* Data Cleaning & Preprocessing
* Exploratory Data Analysis (EDA)
* Baseline Modeling with Logistic Regression
* Class Imbalance Handling
* XGBoost Modeling
* Threshold Optimization
* Feature Importance Analysis
* Model Explainability using SHAP

---

## Business Problem

Loan defaults directly impact profitability and risk exposure for lenders.

The goal is to identify high-risk borrowers before loan approval so that lending institutions can:

* Reduce default losses
* Improve credit risk assessment
* Make more informed lending decisions
* Optimize loan approval strategies

---

## Dataset

**Source:** Lending Club Loan Dataset

### Final Dataset

* Records: ~1.3 Million
* Features: 148
* Target Variable: `default`

Target Definition:

| Value | Meaning               |
| ----- | --------------------- |
| 0     | Fully Paid            |
| 1     | Charged Off (Default) |

Class Distribution:

| Class      | Percentage |
| ---------- | ---------- |
| Fully Paid | ~80%       |
| Default    | ~20%       |

---

## Project Workflow

### 1. Data Cleaning

* Removed irrelevant features
* Handled missing values
* Removed leakage-prone variables
* Encoded categorical features
* Saved cleaned dataset in Parquet format

### 2. Exploratory Data Analysis

Key analyses included:

* Default distribution
* Loan grade analysis
* Interest rate analysis
* Debt-to-Income (DTI) analysis
* Verification status analysis
* Loan purpose analysis
* Correlation analysis

### Key EDA Findings

* Higher loan grades showed substantially higher default rates
* Small business loans exhibited the highest default risk
* Longer loan terms were associated with increased default probability
* Higher DTI ratios increased default risk
* Higher interest rates correlated with higher default rates
* Mortgage holders generally exhibited lower default risk

---

## Modeling Approach

### Logistic Regression

A baseline Logistic Regression model was developed to establish benchmark performance.

### Balanced Logistic Regression

Class imbalance was addressed using class weighting to improve detection of default cases.

### XGBoost

XGBoost was selected due to its ability to:

* Capture non-linear relationships
* Model feature interactions
* Handle large datasets efficiently
* Provide robust feature importance metrics

### Threshold Analysis

Different probability thresholds were evaluated to balance:

* Precision
* Recall
* Business risk considerations

---

## Model Performance

### Model Comparison

| Model                            | ROC-AUC | Recall | Precision | F1 Score |
| -------------------------------- | ------- | ------ | --------- | -------- |
| Logistic Regression              | 0.716   | 0.10   | 0.54      | 0.17     |
| Balanced Logistic Regression     | 0.717   | 0.65   | 0.33      | 0.44     |
| Balanced XGBoost                 | 0.732   | 0.67   | 0.33      | 0.45     |
| XGBoost (Without Grade/SubGrade) | 0.730   | 0.67   | 0.33      | 0.45     |

### Observations

* XGBoost achieved the best overall performance.
* Handling class imbalance had a larger impact than changing algorithms.
* Balanced XGBoost identified approximately 67% of defaulting borrowers.
* ROC-AUC improved from 0.716 to 0.732.

---

## Feature Importance

Top predictive features included:

* Sub Grade
* Loan Term
* Grade
* Debt-to-Income Ratio (DTI)
* Interest Rate
* Annual Income
* Loan Amount
* Mortgage Account Count
* Home Ownership Status

---

## Feature Ablation Experiment

To test model robustness, `grade` and `sub_grade` were removed and the model was retrained.

### Results

| Model                  | ROC-AUC |
| ---------------------- | ------- |
| With Grade/SubGrade    | 0.732   |
| Without Grade/SubGrade | 0.730   |

### Conclusion

The minimal performance drop indicates that the model is not solely dependent on Lending Club's internal grading system and can still learn meaningful borrower risk patterns from other financial attributes.

---

## SHAP Explainability

SHAP (SHapley Additive exPlanations) was used to interpret model predictions.

Key findings:

* Higher sub-grades significantly increased default risk.
* Longer loan terms increased default probability.
* Higher DTI values pushed predictions toward default.
* Higher annual income reduced default risk.
* Mortgage ownership generally reduced default probability.

SHAP analysis helped explain both global model behavior and individual borrower risk drivers.

---

## Key Business Insights

1. Borrower credit quality remains the strongest predictor of default.
2. Long-term loans carry substantially higher risk.
3. Small business loans exhibit elevated default rates.
4. High debt burden significantly increases default probability.
5. Income and mortgage ownership are strong indicators of repayment stability.
6. The model can identify a majority of defaulting borrowers while maintaining reasonable predictive performance.

---

## Tech Stack

* Python
* Pandas
* NumPy
* Scikit-Learn
* XGBoost
* SHAP
* Matplotlib
* Seaborn
* Jupyter Notebook

---

## Repository Structure

```text
loan-default-risk/
│
├── data/
│   └── loan_clean.parquet
│
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_logistic_regression.ipynb
│   ├── 04_xgboost.ipynb
│   ├── 05_model_explainability.ipynb
│   └── sql_analysis.ipynb
│
├── README.md
│
└── requirements.txt
```

---

## Future Improvements

* Hyperparameter tuning using Optuna
* Cost-sensitive learning
* SQL-based risk analysis layer
* Model deployment using FastAPI
* Interactive dashboard using Power BI or Streamlit

