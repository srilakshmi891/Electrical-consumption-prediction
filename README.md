# Electricity Consumption Prediction & Energy Analytics ⚡

An end-to-end, production-grade Data Science and Machine Learning project designed to predict active electricity consumption (kWh) on 15-minute intervals for an industrial manufacturing facility. Includes a feature engineering pipeline, model comparison across 7 regression algorithms, hyperparameter tuning, an interactive Streamlit web dashboard, and a Power BI layout specification.

---

## 📂 Project Folder Structure

```
Electricity Consumption Prediction/
├── data/
│   ├── raw/                          # Raw CSV files
│   │   └── Steel_industry_data.csv   # Target dataset (35,215 rows)
│   └── processed/                    # Cleaned & scaled datasets
│       ├── processed_data.csv        # Scaled engineered features dataset
│       ├── scaler.joblib             # Saved StandardScaler
│       └── label_encoders.joblib     # Saved LabelEncoders
├── models/
│   ├── best_model.joblib             # Saved optimized XGBoost model
│   └── [other_models].joblib         # Benchmarked baseline models
├── reports/
│   ├── figures/                      # All 12 visual charts (EDA & Diagnostics)
│   └── model_comparison.csv          # Comparative performance table
├── dashboard/
│   ├── dashboard_data.csv            # Power BI raw import file
│   └── dashboard_design.md           # Dashboard visual specification blueprint
├── app/
│   └── streamlit_app.py              # Interactive Streamlit application
├── docs/
│   ├── project_documentation.md      # Full technical documentation report
│   ├── interview_questions.md        # Interview Q&A guide (15 questions)
│   └── resume_description.md         # Resume bullet points & skills list
├── src/
│   ├── data_loader.py                # Loads data & describes features
│   ├── data_preprocessing.py         # Missing values, duplicates, Winsorization
│   ├── feature_engineering.py        # Temporal & electrical feature creation
│   ├── eda.py                        # Renders 9 visual EDA charts
│   ├── model_training.py             # Trains all 7 baseline models
│   ├── model_evaluation.py           # Compares models & runs residual diagnostics
│   └── utils.py                      # centralized path & constants helpers
├── requirements.txt                  # Python dependencies
└── README.md                         # Project main page
```

---

## 🏆 Model Performance Summary (Sorted by $R^2$ Score)

| Model | MAE (kWh) | MSE | RMSE (kWh) | $R^2$ Score | Training Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **🏆 XGBoost** | **1.342** | **3.629** | **1.905** | **0.9391** | **0.45s** |
| Random Forest | 1.377 | 3.763 | 1.939 | 0.9369 | 12.89s |
| Gradient Boosting | 1.378 | 3.793 | 1.947 | 0.9363 | 18.36s |
| Linear Regression | 1.449 | 4.170 | 2.042 | 0.9300 | 0.03s |
| Ridge Regression | 1.450 | 4.177 | 2.043 | 0.9299 | 0.00s |
| Lasso Regression | 1.476 | 4.288 | 2.070 | 0.9280 | 0.20s |
| Decision Tree | 1.505 | 4.572 | 2.138 | 0.9233 | 0.37s |

*Tuned XGBoost Regressor parameters: `{'subsample': 0.7, 'n_estimators': 200, 'max_depth': 5, 'learning_rate': 0.05, 'colsample_bytree': 1.0}`, giving test R² of **0.939155**.*

---

## 🛠️ Step-by-Step Execution Guide

### 1. Setup Environment
Ensure you have Python 3.12 installed. Create a virtual environment and install the required dependencies:
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Generate/Download Data
Generate the baseline dataset containing anomalies and missing values (matching the Kaggle schema):
```bash
python src/generate_synthetic_data.py
```
*(Alternatively, download `Steel_industry_data.csv` from [Kaggle](https://www.kaggle.com/datasets/csafrit2/steel-industry-energy-consumption) and save it directly in `data/raw/`)*

### 3. Run Preprocessing & Feature Engineering
Execute the feature engineering pipeline. This loads the raw data, applies imputations, deduplication, and outliers treatment, extracts temporal and domain features, and standardizes the outputs:
```bash
python src/feature_engineering.py
```

### 4. Run Visualizations & EDA
Generate all 9 exploratory data analysis plots, which will be saved in `reports/figures/`:
```bash
python src/eda.py
```

### 5. Train & Evaluate Models
Train all 7 candidate algorithms, generate comparative evaluation tables, and render regression residual diagnostic plots:
```bash
python src/model_training.py
python src/model_evaluation.py
```

### 6. Hyperparameter Tuning
Optimize the best performing XGBoost model and save the optimized binary file:
```bash
python src/hyperparameter_tuning.py
```

### 7. Export Power BI Datasets
Compile and export the raw predicted metrics in physical units for Power BI:
```bash
python src/export_dashboard_data.py
```

### 8. Run Streamlit Application
Launch the interactive dashboard to run predictions in real-time:
```bash
streamlit run app/streamlit_app.py
```
*Access the UI in your browser at `http://localhost:8501`*
