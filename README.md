# 📊 Telco Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/ML-XGBoost%20%7C%20Scikit--learn-orange)
![Status](https://img.shields.io/badge/Status-Completed-success)
![License](https://img.shields.io/badge/License-MIT-green)
![Made with ❤️](https://img.shields.io/badge/Made%20with-%E2%9D%A4-red)

## 🧠 Project Overview

This is an **educational project** aimed at analyzing a telecom company’s customer data to build a **machine learning model** that predicts which clients are most likely to cancel their subscriptions (**“churn”**).

Rather than producing a simple “Yes/No” output, the goal is to deliver a **prioritization engine**: a ranked list of active customers sorted by churn risk, allowing the retention team to focus on the most at-risk clients.

## 🧱 Project Structure

```
ML-churn-model/
│
├── data/
│   ├── raw/
│   │   └── WA_Fn-UseC_-Telco-Customer-Churn.csv   # Raw data
│   └── processed/
│       └── telco_clean.csv                        # Cleaned data
│
├── Notebooks/
│   └── churn_model_xgb.joblib                     # Final trained model
│
├── 01_churn_telco_eda.py                          # EDA + cleaning
├── 02_churn_telco_model-2.py                      # Training, comparison, optimization
├── top_200_churn.py                               # Scoring script (production)
└── README.md                                      # This file
```

## ⚙️ Modeling Workflow

### 1️⃣ Data Exploration & Cleaning (`01_churn_telco_eda.py`)

- Load raw data  
- Fix missing `TotalCharges` values  
- Analyze target imbalance (73% non-churn)  
- Study correlations and feature importance  
- Clean categorical variables (e.g. group `"No internet service"` → `"No"`)  
- Save the processed dataset to `data/processed/telco_clean.csv`

### 2️⃣ Model Training & Optimization (`02_churn_telco_model-2.py`)

1. **Baseline Models:** Tested Logistic Regression, Random Forest, XGBoost, LightGBM (optimized for Recall)  
   - **Result:** XGBoost best — Recall: 0.81, F1: 0.63

2. **Objective Optimization:** Tuned for **F1-Score**  
   - **Result:** Precision stuck ~0.52

3. **Threshold Tuning:** Manual threshold optimization  
   - **Result:** F1 improved to 0.64 (threshold = 0.54)

4. **Feature Engineering:** Added new features  
   - `ServiceCount` — Number of optional services  
   - `NoSupportFlag` — No OnlineSecurity **and** no TechSupport  
   - `ChargesPerTenure` — Cost-to-tenure ratio  
   - `Contract_Service` — Contract type + internet service

5. **Final Model:** Retrained XGBoost on new features + threshold tuning  
   - **Final Results:** F1: 0.64, Precision: 0.52, Recall: 0.82 (Threshold: 0.49)

### 3️⃣ Production Scoring (`top_200_churn.py`)

- Uses `predict_proba()` to generate **risk scores** instead of Yes/No predictions.  
- Workflow: load model → load active customers → apply feature engineering → compute risk → save `top_at_risk_client.csv` (Top 200 clients by risk)

## 🚀 How to Use

### 📦 Requirements

```bash
pip install pandas numpy scikit-learn xgboost lightgbm joblib
```

### 🧩 Step 1 — Train the model (Optional)

Pretrained model: `Notebooks/churn_model_xgb.joblib`

```bash
python 01_churn_telco_eda.py
python 02_churn_telco_model-2.py
```

➡️ Generates `churn_model_xgb.joblib`

### 📈 Step 2 — Generate churn risk list

```bash
python top_200_churn.py
```

Output: `top_at_risk_client.csv` → sorted list of active customers by decreasing risk

## 🧮 Summary

| Step | Script | Purpose |
|:-----|:--------|:--------|
| 1️⃣ | 01_churn_telco_eda.py | Data exploration & cleaning |
| 2️⃣ | 02_churn_telco_model-2.py | Model training & optimization |
| 3️⃣ | top_200_churn.py | Scoring & prioritization |

## 📊 Key Results

| Metric | Value |
|:-------|:-----|
| Model | XGBoost |
| F1-Score | 0.64 |
| Precision | 0.52 |
| Recall | 0.82 |
| Optimal Threshold | 0.49 |

## 👨‍💻 Author

Project by: Abderrahmane El Fassi 
📅 2025  
💡 Data Science / Machine Learning — Telco Churn Prediction  
🔗 [GitHub](https://github.com/fritoure1) • [LinkedIn](https://www.linkedin.com/in/abderrahmane-el-fassi-8a8a85295/)
