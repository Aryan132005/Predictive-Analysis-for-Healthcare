# 🏥 Predictive Analytics for Healthcare: Forecasting Patient Length of Stay in Urban Hospitals

[![Python](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/ML-LightGBM%20%7C%20XGBoost%20%7C%20Scikit--Learn-emerald)](https://scikit-learn.org/)
[![Dashboard](https://img.shields.io/badge/Streamlit-Interactive%20App-red?logo=streamlit)](https://streamlit.io/)
[![Status](https://img.shields.io/badge/Status-Completed-success)](#)

A portfolio-grade Data Science and Full-Stack Machine Learning project designed to forecast inpatient **Length of Stay (LOS)** in urban hospitals using clinical, demographic, and operational metrics.

---

## 🌟 Executive Summary

Inpatient **Length of Stay (LOS)** is one of the most vital metrics in healthcare operations. Accurate LOS forecasting enables hospital administrators to:
- **Optimize Bed Occupancy**: Prevent overcrowding and emergency department boarding.
- **Improve Resource Allocation**: Plan ICU staffing ratios and surgical room schedules efficiently.
- **Reduce Operational Costs**: Minimize unnecessary patient stay extensions while ensuring high-quality clinical outcomes.

This project delivers a complete, reproducible **End-to-End Machine Learning Solution** featuring a top-to-bottom Jupyter Notebook, trained regression model artifacts, and an interactive **Streamlit Web Application** built with glassmorphism UI, Plotly charts, and real-time patient stay simulation.

---

## 📊 Dataset Overview

The dataset contains **5,200 patient admission records** capturing demographic, clinical severity, diagnostic intensity, and operational attributes.

| Feature Name | Type | Description |
| :--- | :--- | :--- |
| `patient_id` | String (ID) | Anonymized patient identifier |
| `age` | Integer | Patient age (18 to 92 years) |
| `gender` | Categorical | Male, Female, Other |
| `bmi` | Float | Body Mass Index (kg/m²) |
| `admission_type` | Categorical | Emergency, Elective, Urgent |
| `department` | Categorical | Cardiology, General Surgery, Internal Medicine, Neurology, Orthopedics, Oncology |
| `severity_illness` | Categorical | Mild, Moderate, Severe, Extreme |
| `comorbidity_index` | Integer | Charlson Comorbidity Index score (0 to 5) |
| `num_lab_procedures` | Integer | Total diagnostic lab tests performed (5 to 105) |
| `num_medications` | Integer | Number of unique medications prescribed (1 to 38) |
| `prior_admissions_1yr` | Integer | Inpatient stays in prior 12 months (0 to 5) |
| `emergency_dept_visits`| Integer | Emergency department visits in prior 12 months (0 to 4) |
| `insurance_type` | Categorical | Private, Medicare, Medicaid, Uninsured |
| `icu_stay` | Categorical | Requires ICU admission during stay (Yes/No) |
| `admission_day` | Categorical | Day of week of admission |
| `blood_pressure_systolic` | Integer | Resting systolic blood pressure (mmHg) |
| `glucose_level` | Float | Fasting blood glucose level (mg/dL) |
| **`length_of_stay`** | **Float (Target)** | **Total inpatient stay duration in days (1.0 to 32.0 days)** |

---

## ⚡ Machine Learning Benchmarks

We evaluated 4 distinct machine learning algorithms using 80/20 train-test splitting and 5-fold cross validation. Data scaling and One-Hot encoding were fit **strictly on training data** to prevent data leakage.

| Algorithm | Train R² | Test R² | Test MAE (Days) | Test RMSE (Days) | Overfit Delta (R²) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression** | 0.8651 | 0.8648 | 0.9242 | 1.1666 | 0.0003 |
| **Tuned LightGBM Regressor (Selected)** | **0.8845** | **0.8519** | **0.9697** | **1.2211** | **0.0326** |
| **XGBoost Regressor** | 0.8891 | 0.8446 | 0.9989 | 1.2509 | 0.0445 |
| **LightGBM (Baseline)** | 0.8885 | 0.8440 | 0.9927 | 1.2533 | 0.0445 |
| **Random Forest Regressor** | 0.9701 | 0.7955 | 1.1405 | 1.4351 | 0.1746 |

### Key Findings:
- **Tuned LightGBM** achieved an outstanding **$R^2$ score of 0.852** with a **Mean Absolute Error (MAE) of 0.97 days (~23 hours)**.
- **Top Predictive Drivers**:
  1. **ICU Stay Requirement**: Admission to the ICU adds an average of ~4.5 days.
  2. **Clinical Department**: Oncology and Neurology exhibit longer recovery baselines.
  3. **Diagnostic & Medication Load**: High diagnostic intensity directly correlates with longer recovery timelines.

---

## 📁 Repository Directory Structure

```
Predictive Analytics for Healthcare/
├── data/
│   ├── hospital_los_raw.csv         # Raw synthetic dataset with noise & missing values
│   ├── hospital_los_clean.csv       # Cleaned & preprocessed dataset
│   └── data_dictionary.csv          # Field definitions & data types
├── notebook/
│   └── predictive_analytics_los.ipynb # Executable 15-step ML workflow notebook
├── models/
│   ├── best_los_model.pkl           # Persisted Tuned LightGBM regressor
│   ├── preprocessor.pkl             # Fitted ColumnTransformer (StandardScaler + OHE)
│   └── model_metadata.json          # Metrics, parameters, and feature importances
├── app/
│   ├── app.py                       # Interactive Streamlit Web Application
│   └── style.css                    # Custom CSS styling (Glassmorphism & CSS Animations)
├── assets/                          # App visual assets and screenshots
└── README.md                        # Documentation & setup guide
```

---

## 🚀 How to Run the Project Locally

### 1. Prerequisites & Installation

Clone or navigate to the project directory and install required dependencies:

```bash
pip install pandas numpy scikit-learn xgboost lightgbm plotly streamlit matplotlib seaborn joblib nbformat
```

### 2. Running the Jupyter Notebook

Open and run the notebook top-to-bottom:

```bash
jupyter notebook notebook/predictive_analytics_los.ipynb
```

Or execute directly via command line:

```bash
python -m nbconvert --execute --to notebook --inplace notebook/predictive_analytics_los.ipynb
```

### 3. Launching the Interactive Web Application

Launch the Streamlit web dashboard:

```bash
streamlit run app/app.py
```

The application will open automatically in your browser at `http://localhost:8501`.

---

## 💻 Web Application Features

The interactive web app includes 6 dynamic modules:
1. **🏠 Overview**: Key metric cards (Total Patients, Avg Stay, R² Score, MAE), hero banner, high-level dataset summary.
2. **🔍 Data Explorer**: Searchable and filterable interactive table of raw vs clean datasets with CSV export capabilities.
3. **📊 EDA Dashboard**: Filterable Plotly visual analytics (histogram, department boxplots, correlation heatmap, scatter matrix) with **one-line insight captions**.
4. **⚡ Model Performance**: Model comparison bench, actual vs predicted scatter plots, residual diagnostics, horizontal feature importance chart.
5. **🎯 Predict Length of Stay**: Live patient intake simulator with instant prediction displays, 95% confidence intervals, risk badge classifications, and top driver explanations.
6. **ℹ️ About & Methodology**: Non-technical methodology guide written for hospital administrators.

---

## 📜 License & Credits

Developed as a Data Science & Full-Stack Machine Learning Portfolio Capstone.  
Built with **Python**, **Scikit-Learn**, **LightGBM**, **Plotly**, and **Streamlit**.
