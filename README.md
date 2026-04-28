# Customer Churn & Revenue Retention Predictor

## Overview
This project builds a machine learning model to predict customer churn using a real-world telecom dataset. The goal is to identify customers likely to leave so businesses can take proactive retention actions.

---

## Business Problem
Customer churn directly impacts revenue. Retaining existing customers is significantly cheaper than acquiring new ones. This project focuses on maximizing **recall (sensitivity)** to ensure at-risk customers are identified early.

---

## Dataset
- Telecom customer dataset
- 7000+ records
- Features include:
  - Demographics
  - Account information
  - Service usage
  - Billing details

---

## Data Preprocessing
- Converted `TotalCharges` to numeric and handled missing values
- Removed irrelevant column (`customerID`)
- Encoded categorical variables using one-hot encoding
- Split data into training and testing sets
- Applied feature scaling for Logistic Regression

---

## Models Used
- Logistic Regression (baseline + tuned)
- Random Forest
- XGBoost

---

## Model Evaluation Metrics
- Accuracy
- Recall (Sensitivity)
- Specificity
- ROC-AUC

---

## Results Summary

| Model | Recall | Specificity | AUC |
|------|--------|------------|-----|
| Logistic Regression | **~87%** | Moderate | ~0.84 |
| Random Forest | ~80% | Balanced | ~0.84 |
| XGBoost | ~66% | **High (~82%)** | ~0.83 |

---

## Final Model Selection

**Logistic Regression (Threshold = 0.4)** was selected as the best model.

### Reason:
- Highest recall → captures most churn customers
- Acceptable tradeoff with false positives
- Better suited for business objective (retention)

---

## Key Insights
- Customers with month-to-month contracts are more likely to churn
- Lack of tech support and higher charges increase churn probability
- Longer tenure reduces churn likelihood

---

## Visualizations
- Confusion Matrix
- ROC Curve (Model Comparison)
- Feature Importance

(See `outputs/plots/`)

---

## Project Structure
churn-prediction/
├── data/
│ ├── raw/
│ └── processed/
├── notebooks/
├── src/
│ ├── preprocess.py
│ ├── train.py
│ ├── evaluate.py
│ └── main.py
├── models/
├── outputs/
│ ├── metrics/
│ └── plots/
├── README.md


---

## How to Run
# Activate virtual environment
source venv/bin/activate

# Run pipeline
cd src
python main.py

# Future Improvements
Hyperparameter tuning
Deploy model using API
Add real-time prediction pipeline

# Author
Lokesh Mandarapu
