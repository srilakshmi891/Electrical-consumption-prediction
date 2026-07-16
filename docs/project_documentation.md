# Technical Project Documentation — Energy Analytics Portal

## 1. Project Overview & Business Case

### 1.1 The Business Problem
Electricity is a critical cost driver in the manufacturing industry, particularly in heavy sectors like steel production, where power costs make up **20–40%** of total operating overhead. Standard utility structures penalize factories that exceed peak contracted power usage with "demand charges". Without automated prediction utilities:
*   Factory managers cannot forecast load patterns or schedule heavy batches to avoid peak periods.
*   System operators cannot balance local grid demands, leading to potential outages.
*   Sustainability teams struggle to report accurate Scope 2 carbon emission data.

### 1.2 Objective
This project builds an end-to-end Machine Learning pipeline to predict electricity consumption (kWh) on 15-minute intervals for a steel manufacturing facility. The predictive outputs are surfaced in a Streamlit web application and integrated into a Power BI dashboard, enabling operational cost savings through automated load-shifting decisions.

---

## 2. Dataset Architecture

*   **Primary Source:** [Steel Industry Energy Consumption Dataset (Kaggle)](https://www.kaggle.com/datasets/csafrit2/steel-industry-energy-consumption)
*   **Dimensions:** 35,040 rows (15-minute interval logs spanning one calendar year)
*   **Target Column:** `Usage_kWh` (Active power consumption in kilowatt-hours)

### 2.1 Feature Definitions
*   `date`: The timestamp of the reading.
*   `Lagging_Current_Reactive.Power_kVarh`: Reactive power drawn by inductive loads (motors, coils).
*   `Leading_Current_Reactive_Power_kVarh`: Reactive power from capacitive elements.
*   `CO2(tCO2)`: Emitted carbon dioxide proxy.
*   `Lagging_Current_Power_Factor` & `Leading_Current_Power_Factor`: Electrical efficiency metrics.
*   `NSM`: Number of Seconds from Midnight (0 to 86,400).
*   `WeekStatus`: Categorical flag indicating a Weekday or Weekend.
*   `Day_of_week`: Day name (Monday–Sunday).
*   `Load_Type`: Categorical load classification (`Light_Load` / `Medium_Load` / `Maximum_Load`).

---

## 3. Preprocessing & Feature Engineering Pipeline

The data pipeline runs sequentially on raw CSV files, executing data cleaning, feature extraction, encoding, and standardization.

```
┌───────────┐     ┌───────────────┐     ┌─────────────┐     ┌─────────────────────┐     ┌──────────┐
│  Raw CSV  │ ──> │ Impute & Clean│ ──> │ Feature Eng │ ──> │ Encode Categoricals │ ──> │ Standard │
│  Dataset  │     │ (Median/Mode) │     │ (Ratios/TOD)│     │  (Label & One-Hot)  │     │ Scaling  │
└───────────┘     └───────────────┘     └─────────────┘     └─────────────────────┘     └──────────┘
```

### 3.1 Data Cleaning & Preprocessing
1.  **Missing Value Imputation:**
    *   *Numerical Features:* Filled using column medians, ensuring robustness to extreme values.
    *   *Categorical Features:* Filled using column modes (most frequent categories).
    *   *Date column:* Forward-filled to preserve chronological order.
2.  **Deduplication:** Dropped duplicate records using `drop_duplicates(keep='first')`.
3.  **Outlier Capping:** Applied Winsorization capping at IQR bounds ($Q1 - 1.5 \times IQR$ and $Q3 + 1.5 \times IQR$) to limit extreme sensor anomalies without losing valid observations.

### 3.2 Feature Engineering (Target Leakage Mitigation)
During development, a target leakage bug was identified where `CO2_per_kWh` (emissions divided by active usage) and `Usage_PF_Interaction` (usage multiplied by power factor) leaked target active power information directly. These features were removed. 
The final pipeline extracts:
*   **Temporal Features:** `Hour`, `Month`, `Day`, `DayOfWeek`, `DayOfYear`, `Quarter`, `IsWeekend`.
*   **Time of Day Classification:** Categorizes intervals into `Morning` (6 AM–12 PM), `Afternoon` (12 PM–5 PM), `Evening` (5 PM–10 PM), and `Night` (10 PM–6 AM).
*   **Domain Power Features:**
    *   `Total_Reactive_Power` = Lagging Reactive Power + Leading Reactive Power.
    *   `Power_Factor_Ratio` = Lagging PF / Leading PF.
    *   `Power_Factor_Difference` = Leading PF - Lagging PF.
    *   `Lagging_Reactive_PF_Ratio` = Lagging Power / Lagging PF.
    *   `Leading_Reactive_PF_Ratio` = Leading Power / Leading PF.

### 3.3 Categorical Encoding & Standardization
*   `WeekStatus` is label-encoded (0/1).
*   `Day_of_week`, `Load_Type`, and `Time_of_Day` are one-hot encoded with `drop_first=True` to avoid the dummy variable trap.
*   Numerical features are standardized to a mean of 0 and standard deviation of 1 using `StandardScaler`. The target variable `Usage_kWh` is kept in raw units.

---

## 4. Modeling & Performance Metrics

Seven models were trained and compared using an 80/20 train/test split.

### 4.1 Evaluation Summary (Test Set)

| Model | MAE (kWh) | MSE | RMSE (kWh) | $R^2$ Score | Training Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **🏆 XGBoost** | **1.342** | **3.629** | **1.905** | **0.9391** | **0.45s** |
| Random Forest | 1.377 | 3.763 | 1.939 | 0.9369 | 12.89s |
| Gradient Boosting | 1.378 | 3.793 | 1.947 | 0.9363 | 18.36s |
| Linear Regression | 1.449 | 4.170 | 2.042 | 0.9300 | 0.03s |
| Ridge Regression | 1.450 | 4.177 | 2.043 | 0.9299 | 0.00s |
| Lasso Regression | 1.476 | 4.288 | 2.070 | 0.9280 | 0.20s |
| Decision Tree | 1.505 | 4.572 | 2.138 | 0.9233 | 0.37s |

*XGBoost was chosen as the optimal production model due to its high accuracy and rapid training latency (30x faster than Random Forest).*

### 4.2 Hyperparameter Tuning
Optimized the XGBoost Regressor using `RandomizedSearchCV` (3-fold cross-validation, 10 iterations) to find the best configuration:
*   `subsample`: 0.7
*   `n_estimators`: 200
*   `max_depth`: 5
*   `learning_rate`: 0.05
*   `colsample_bytree`: 1.0

Tuning reduced the test RMSE to **1.9046 kWh** and increased the $R^2$ score to **0.939155**, which was saved to `models/best_model.joblib`.

---

## 5. System Architecture & Deployment

### 5.1 Streamlit Web Application (`app/streamlit_app.py`)
*   **User Interface:** A premium dark-themed dashboard.
*   **Inputs:** Date and time inputs, load intensity selectors, and sliders for electrical parameters.
*   **Prediction Pipeline:** Automatically extracts temporal components and engineered features, standardizes inputs using the saved scaler, and runs the prediction.
*   **Outputs:** Displays real-time forecasts, estimated costs ($0.15/kWh rate), carbon emissions intensity metrics, and interactive diagnostic charts.

### 5.2 Power BI Dashboard Layout (`dashboard/dashboard_design.md`)
Features a 16:9 responsive canvas layout containing:
*   **KPI Cards:** Renders active load averages, forecasted demands, total carbon footprints, and estimated cost savings.
*   **Actual vs. Predicted Trend:** Line and clustered column chart comparing actual consumption against model forecasts.
*   **Load Distribution:** Donut chart separating usage by operational load type.
*   **Shift Profiler:** Area chart highlighting weekday vs. weekend hourly profiles.
*   **Efficiency Scatter:** Compares lagging power factor against active loads to identify utility penalty risks (<85% power factor threshold).
