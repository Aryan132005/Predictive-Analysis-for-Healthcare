# 🏥 Predictive Analytics for Healthcare: Forecasting Inpatient Length of Stay

[![Python](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/ML-LightGBM%20%7C%20Gradient%20Boosting%20%7C%20Scikit--Learn-emerald)](https://scikit-learn.org/)
[![Dashboard](https://img.shields.io/badge/Streamlit-Interactive%20App-red?logo=streamlit)](https://streamlit.io/)
[![Dataset](https://img.shields.io/badge/Dataset-P__1__Length__Of__Stay.csv%20(61.6k)-purple)](#-dataset-overview)
[![Status](https://img.shields.io/badge/Status-Completed-success)](#)

A portfolio-grade Data Science and Full-Stack Machine Learning project designed to forecast inpatient **Length of Stay (LOS)** across regional hospital networks using clinical biomarkers, vitals, facility metrics, and pre-existing comorbidity flags.

---

## 🌟 Executive Summary

Inpatient **Length of Stay (LOS)** is one of the most vital metrics in healthcare operations. Accurate LOS forecasting enables hospital administrators to:
- **Optimize Bed Occupancy**: Prevent overcrowding and emergency department boarding across facility networks.
- **Improve Resource Allocation**: Plan nurse-to-patient staffing ratios and surgical room schedules efficiently.
- **Reduce Operational Costs**: Minimize unnecessary patient stay extensions while ensuring high-quality clinical outcomes.

This project delivers a complete, reproducible **End-to-End Machine Learning Solution** built on **61,680 patient stay records** (`P_1_Length_Of_Stay.csv`), trained regression model artifacts, and an interactive **Streamlit Web Application** featuring glassmorphism UI, Plotly charts, and real-time patient stay simulation.

---

## 📊 Dataset Overview (`P_1_Length_Of_Stay.csv`)

The primary dataset contains **61,680 patient admission records** capturing 28 clinical, lab, comorbidity, and operational attributes across 5 regional hospital facilities (`A`, `B`, `C`, `D`, `E`).

| Feature Name | Data Type | Description |
| :--- | :--- | :--- |
| `eid` | Integer (ID) | Encounter / Patient Unique Identifier |
| `vdate` | String (Date) | Admission Visit Date |
| `rcount` | Categorical | Prior readmission count (`0`, `1`, `2`, `3`, `4`, `5+`) |
| `gender` | Categorical | Biological Gender (`F`, `M`) |
| `facid` | Categorical | Hospital Facility Identifier (`A`, `B`, `C`, `D`, `E`) |
| `hematocrit` | Float | Hematocrit blood level (g/dL) |
| `neutrophils` | Float | Absolute Neutrophil count (cells/mcL) |
| `sodium` | Float | Serum Sodium level (mEq/L) |
| `glucose` | Float | Fasting Blood Glucose level (mg/dL) |
| `bloodureanitro` | Float | Blood Urea Nitrogen (BUN) level (mg/dL) |
| `creatinine` | Float | Serum Creatinine level (mg/dL) |
| `bmi` | Float | Body Mass Index (kg/m²) |
| `pulse` | Integer | Resting Heart Rate (bpm) |
| `respiration` | Float | Respiratory Rate (breaths/min) |
| `secondarydiagnosisnonicd9` | Integer | Count of non-ICD9 secondary diagnoses |
| **Comorbidity Flags (11)** | Binary (0/1) | Dialysis/Renal, Asthma, Iron Def, Pneumonia, Substance Dep, Major Psych Disorder, Depression, Psychotherapy, Fibrosis, Malnutrition, Hemoglobinopathy |
| `discharged` | String (Date) | Hospital Discharge Date *(Excluded from model training to prevent data leakage)* |
| **`lengthofstay`** | **Integer (Target)** | **Total inpatient stay duration in days (1 to 17 days)** |

---

## ⚡ Machine Learning Benchmarks

We evaluated 5 distinct machine learning algorithms on 49,344 training records and benchmarked on 12,336 holdout test records from `P_1_Length_Of_Stay.csv`. Data scaling and One-Hot encoding were fit **strictly on training data** to prevent data leakage.

| Algorithm | Test R² Score | Test MAE (Days) | Test RMSE (Days) | Test MSE |
| :--- | :---: | :---: | :---: | :---: |
| **Gradient Boosting (Selected)** | **0.9679** | **0.3280** | **0.4196** | **0.1761** |
| **LightGBM Regressor** | **0.9675** | **0.3199** | **0.4222** | **0.1782** |
| **Random Forest Regressor** | 0.9141 | 0.4914 | 0.6864 | 0.4712 |
| **Decision Tree Regressor** | 0.8550 | 0.6320 | 0.8918 | 0.7953 |
| **Ridge Regression** | 0.7624 | 0.8660 | 1.1419 | 1.3038 |

### Key Findings:
- **Gradient Boosting & LightGBM** achieved an outstanding **$R^2$ score of 0.9679** with a **Mean Absolute Error (MAE) of 0.328 days (~7.8 hours)**.
- **Top Predictive Drivers**:
  1. **Lab Biomarkers**: Hematocrit, Neutrophils, Serum Sodium, Blood Urea Nitrogen (BUN), Creatinine.
  2. **Readmission History (`rcount`)**: High readmission counts strongly correlate with extended stays.
  3. **Comorbidity Load**: Multi-comorbidity patients (e.g. Renal Dialysis + Pneumonia + Malnutrition) exhibit extended recovery trajectories.

---

## 📁 Repository Directory Structure

```
Predictive Analytics for Healthcare/
├── data/
│   ├── P_1_Length_Of_Stay.csv       # Full 61.6k patient dataset (28 columns)
│   ├── hospital_los_clean.csv       # Preprocessed dataset with engineered features
│   ├── hospital_los_raw.csv         # Historical baseline dataset
│   └── data_dictionary.csv          # Field definitions & data types
├── notebook/
│   └── predictive_analytics_los.ipynb # Executable ML workflow notebook
├── models/
│   ├── best_los_model.pkl           # Persisted Gradient Boosting regressor
│   ├── preprocessor.pkl             # Fitted ColumnTransformer (StandardScaler + OHE)
│   └── model_metadata.json          # Metrics, parameters, and feature importances
├── app/
│   ├── app.py                       # Interactive Streamlit Web Application
│   └── style.css                    # Custom CSS styling (Glassmorphism & Dark Mode)
├── assets/                          # App visual assets and screenshots
└── README.md                        # Documentation & setup guide
```

---

## 🚀 How to Run the Project Locally

### 1. Prerequisites & Installation

Clone or navigate to the project directory and install required dependencies:

```bash
cd "Predictive Analytics for Healthcare"
pip install pandas numpy scikit-learn lightgbm xgboost streamlit plotly joblib
```

### 2. Run the Interactive Web Application

Launch the Streamlit dashboard:

```bash
streamlit run app/app.py
```

Open your browser at `http://localhost:8501`.

---

## 👤 Author & License

- **Author**: Aryan Saini
- **Email**: aryansaini132005@gmail.com
- **GitHub Repository**: [Aryan132005/Predictive-Analysis-for-Healthcare](https://github.com/Aryan132005/Predictive-Analysis-for-Healthcare)
- **License**: MIT License
