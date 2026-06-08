# 📡 Customer Churn Prediction

<div align="center">

![Python](https://img.shields.io/badge/PYTHON-3.10+-blue?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/SCIKIT--LEARN-1.3+-orange?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBOOST-2.0+-red?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/STREAMLIT-1.35+-ff4b4b?style=for-the-badge&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/PANDAS-2.0+-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Plotly](https://img.shields.io/badge/PLOTLY-5.0+-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)

![Status](https://img.shields.io/badge/STATUS-PRODUCTION%20READY-brightgreen?style=for-the-badge)
![Course](https://img.shields.io/badge/COURSE-MACHINE%20LEARNING-purple?style=for-the-badge)
![Institute](https://img.shields.io/badge/RKMVERI-B2530098-gold?style=for-the-badge)

</div>

<br>

> **A complete end-to-end machine learning pipeline that predicts whether a telecom customer
> will churn, using a Tuned Random Forest model trained on 7,043 customer records —
> deployed as a real-time interactive Streamlit dashboard with prediction history and
> model performance analytics.**

<br>

📓 [Notebook](#-project-structure) · 🌐 [Live App](#-streamlit-app) · 📊 [Results](#-results) · 🚀 [Quick Start](#-quick-start)

---

## 🎯 Project Overview

Customer churn — when existing customers stop using a service — is one of the most
critical business metrics in the telecom industry. Acquiring a new customer costs
**5–7× more** than retaining an existing one. Predicting churn in advance allows
companies to take targeted preventive action before losing a customer.

This project builds a supervised binary classification pipeline that predicts churn
from customer demographic, billing, and service data. The final model achieves a
**ROC-AUC of 0.8568** on held-out test data and is deployed as a three-page
interactive web application.

### What this project does:

- 🔍 **Explores** the dataset with 7 EDA visualisations revealing key churn drivers
- 🧹 **Preprocesses** data — handles missing values, one-hot encoding, feature scaling
- ⚖️ **Balances** class imbalance using SMOTE (oversampling minority churn class)
- 🤖 **Trains and compares** 4 models: Logistic Regression, Decision Tree, Random Forest, XGBoost
- 🔧 **Tunes** the best model using RandomizedSearchCV
- 📊 **Evaluates** with ROC-AUC, confusion matrix, precision, recall, F1-score
- 🌐 **Deploys** as a Streamlit web app with predict, dashboard, and history pages

---

## 📁 Project Structure

```
churn-predictor/
│
├── CustomerChurnPrediction.ipynb   # Complete ML pipeline notebook
├── app.py                          # Streamlit web application
├── requirements.txt                # Python dependencies
├── WA_Fn-UseC_-Telco-Customer-Churn_2.csv   # Dataset
├── customer_churn_model.pkl        # Trained model package (generated on run)
└── README.md
```

---

## 📊 Dataset

| Property | Value |
|----------|-------|
| Source | [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| Records | 7,043 customers |
| Features | 20 predictors + 1 target |
| Target | Churn: Yes (26.5%) / No (73.5%) |
| Missing values | Zero (11 blank strings in TotalCharges handled) |

**Key features:** `tenure`, `MonthlyCharges`, `Contract`, `InternetService`,
`PaymentMethod`, `OnlineSecurity`, `TechSupport`, and 13 others.

---

## 🔬 Methodology

```
Raw Data (7,043 rows, 21 cols)
        │
        ▼
EDA — 7 visualisations (distributions, box plots, churn rates, heatmap)
        │
        ▼
Preprocessing
  ├── Drop customerID, TotalCharges (multicollinear, corr=0.83)
  ├── Fix blank TotalCharges → 0.0
  ├── One-Hot Encoding (19 → 30 columns)
  └── StandardScaler on tenure & MonthlyCharges
        │
        ▼
Train/Test Split — 80% / 20% (stratified)
5,634 train rows │ 1,409 test rows
        │
        ▼
SMOTE on training data only
4,139 / 1,495 → 4,139 / 4,139 (balanced)
        │
        ▼
5-Fold Cross-Validation → Compare 4 models
        │
        ▼
Test Set Evaluation → Pick best model
        │
        ▼
RandomizedSearchCV Tuning on Random Forest
        │
        ▼
Save model + scaler + feature columns → .pkl
        │
        ▼
Streamlit Web App
```

---

## 📈 Results

### 5-Fold Cross-Validation (Training Data)

| Model | Mean ROC-AUC | Std |
|-------|-------------|-----|
| Random Forest | **0.9188** | 0.0207 |
| XGBoost | 0.9055 | 0.0318 |
| Logistic Regression | 0.8787 | 0.0298 |
| Decision Tree | 0.7773 | 0.0303 |

### Test Set Performance

| Model | Accuracy | ROC-AUC | Precision | Recall | F1 |
|-------|----------|---------|-----------|--------|----|
| Logistic Regression | 0.7608 | **0.8322** | 0.5362 | 0.7326 | 0.6192 |
| Random Forest | 0.7615 | 0.8197 | 0.5450 | 0.6150 | 0.5779 |
| XGBoost | 0.7601 | 0.8100 | 0.5388 | 0.6684 | 0.5967 |
| Decision Tree | 0.6991 | 0.6465 | 0.4442 | 0.5321 | 0.4842 |
| **Tuned Random Forest** | **0.7638** | **0.8568** | 0.55 | 0.62 | 0.58 |

### Confusion Matrix (Best Model — Logistic Regression)

```
                 Predicted No    Predicted Churn
Actual No            798 ✅          247 ❌
Actual Churn         100 ❌          274 ✅
```

- **Recall = 73.3%** — caught 274 out of 374 actual churners
- **100 missed churners** (False Negatives) — most costly business error

### Top 5 Features (Tuned Random Forest)

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | tenure | 0.2141 |
| 2 | MonthlyCharges | 0.1918 |
| 3 | Contract_Two year | 0.0646 |
| 4 | OnlineSecurity_Yes | 0.0457 |
| 5 | InternetService_Fiber optic | 0.0439 |

---

## 💡 Key Business Insights

- 📋 **Contract type** is the strongest predictor — month-to-month customers churn
  at **~42%** vs **<3%** for two-year contract customers
- 🆕 **New customers (0–12 months)** are at highest risk — nearly 50% churn in year one
- 🌐 **Fiber optic + high monthly charges** is the highest-risk customer profile
- 🔒 Customers with **Online Security** and **Tech Support** are significantly more loyal
- 💳 **Electronic check** payment users churn more than automatic payment users

---

## 🌐 Streamlit App

The trained model is deployed as a **three-page interactive web application**:

### 🔮 Predict Page
Enter all 18 customer attributes and instantly get:
- Churn probability (%)
- Risk level badge (🔴 HIGH / 🟡 MEDIUM / 🟢 LOW)
- Recommended business action
- Key risk signal breakdown bars

### 📊 Dashboard Page
- Model performance metric cards (ROC-AUC, Accuracy, Sample count, Churn rate)
- Model comparison bar chart (CV vs Test AUC for all 4 models)
- Top 10 Feature Importance chart
- Confusion Matrix heatmap
- Churn Rate by Contract Type

### 📋 History Page
- Session-based prediction log
- Risk distribution donut chart
- Scrollable prediction records with timestamps

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/churn-predictor.git
cd churn-predictor
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the notebook (to train and save the model)
```bash
jupyter notebook CustomerChurnPrediction.ipynb
```
Run all cells — this generates `customer_churn_model.pkl`

### 4. Launch the Streamlit app
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.10+ |
| Data | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn, Plotly |
| ML Models | Scikit-learn, XGBoost |
| Imbalance Handling | imbalanced-learn (SMOTE) |
| Web App | Streamlit |
| Model Persistence | pickle |

---

## 📚 References

1. [Scikit-learn Documentation](https://scikit-learn.org/)
2. [Kaggle — Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
3. Chawla et al. "SMOTE: Synthetic Minority Over-sampling Technique." *JAIR*, 2002.
4. Kevin Patrick Murphy. *Probabilistic Machine Learning: An Introduction*. MIT Press, 2022.

---

## 👤 Author

**Sayan Goswami**
Student ID: B2530098
Department of Computer Science
Ramakrishna Mission Vivekananda Educational & Research Institute, Belur Math

---

<div align="center">
<sub>Machine Learning Course Project · RKMVERI · 2026</sub>
</div>
