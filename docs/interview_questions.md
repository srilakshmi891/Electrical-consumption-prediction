# Interview Preparation Questions — Electricity Consumption Prediction

This guide contains 15 detailed questions and answers about this project to help you prepare for a Data Science or Machine Learning Engineer interview.

---

## 🗂️ Categories Covered
1. Business Understanding & Domain Knowledge
2. Data Preprocessing & Pipeline Engineering
3. Target Leakage & Debugging
4. Model Selection & Optimization
5. Deployment & Production Design

---

## 💬 Questions & Answers

### 1. Business Understanding & Domain Knowledge

#### Q1: Why is predicting electricity consumption important for industrial facilities, and how does your project address this?
**Answer:**
Industrial facilities, like steel plants, consume massive amounts of power, and electricity costs represent 20–40% of their total production budget. Additionally, utilities impose heavy penalties ("demand charges") if a facility exceeds its contracted peak capacity. 
By forecasting consumption 15 minutes ahead, plant operators can schedule power-intensive operations during off-peak hours and shift loads dynamically to avoid peak charges. My project builds an end-to-end forecasting pipeline that outputs precise kWh predictions and feeds a Power BI dashboard to highlight load-shifting ROI.

#### Q2: What is the "Power Factor" (PF) and why did you include it in your feature set?
**Answer:**
Power Factor measures how efficiently electrical power is converted into useful work. It ranges from 0% to 100%. 
In industrial systems with heavy inductive loads (like induction furnaces or electric motors), current lags voltage, drawing "reactive power" that does no actual work but burdens the grid. A low lagging power factor (<85%) is penalized by utility companies. Including lagging and leading power factors as features allows the machine learning model to capture the electrical load efficiency profile of the facility, which strongly correlates with total active power draw (kWh).

---

### 2. Data Preprocessing & Pipeline Engineering

#### Q3: Why did you choose median imputation for missing values instead of mean imputation?
**Answer:**
I chose median imputation for numerical features because the median is robust to outliers, whereas the mean is highly sensitive to them. 
For example, if sensor errors introduce extreme values (or if peak loads are highly skewed), calculating the mean will pull the imputation value away from the true center of the distribution. The median represents the exact 50th percentile of the typical operating states, providing a more stable and representative replacement for missing sensor readings.

#### Q4: Why did you treat outliers using capping (Winsorization) instead of dropping them?
**Answer:**
In industrial energy datasets, extreme values (outliers) often represent genuine, critical operational states (such as maximum peak production loads). 
If I drop these records, I lose valuable training signals for the model when predicting peak demand, which is the most critical time for load management. By capping values at the IQR bounds (Q1 - 1.5*IQR and Q3 + 1.5*IQR), I limit the destabilizing influence of extreme sensor spikes on the model's coefficients while preserving the data points and keeping the sample size intact.

#### Q5: Explain the difference between Label Encoding and One-Hot Encoding in your preprocessing script.
**Answer:**
*   **Label Encoding** maps categories to sequential integers (e.g., `Weekday=0`, `Weekend=1`). I used this for binary categories like `WeekStatus` because it keeps the feature space small without introducing dummy variables.
*   **One-Hot Encoding** creates binary flags (0 or 1) for each individual category, dropping the first category to avoid multicollinearity (the dummy variable trap). I used this for nominal categories like `Day_of_week` and `Load_Type` because they have no natural order. If I used label encoding for days (0 to 6), the model might incorrectly assume that Sunday (6) has 6 times the numeric "value" of Monday (0), which is mathematically incorrect for linear models.

---

### 3. Target Leakage & Debugging

#### Q6: What is target leakage, and how did you detect and resolve it in this project?
**Answer:**
Target leakage occurs when features are included in the model training that contain information about the target variable that would not be available at the time of prediction.
In my initial feature design, I created `CO2_per_kWh` (emissions divided by active power) and `Usage_PF_Interaction` (active power multiplied by power factor). Because active power (`Usage_kWh`) was the target variable, both features leaked the target directly. This resulted in an artificially perfect test $R^2$ of **0.9998**.
I detected this by realizing that `Usage_kWh` was in the formulas of these features. To resolve it, I removed the leaked columns, replacing them with valid, non-leaking domain indicators like `Power_Factor_Difference` (Leading PF - Lagging PF) and reactive-to-PF ratios. This lowered the $R^2$ to a realistic **0.939**, making the model valid and ready for production.

---

### 4. Model Selection & Optimization

#### Q7: Why did you train 7 different models, and how did you evaluate their results?
**Answer:**
I trained a variety of models to benchmark performance across different algorithms:
1.  **Linear/Regularized Models (Linear, Ridge, Lasso Regression):** Good baseline models, fast, but struggle with non-linear relationships.
2.  **Tree-Based Models (Decision Trees, Random Forest):** Capture non-linear patterns and interactions natively.
3.  **Boosting Ensembles (Gradient Boosting, XGBoost):** Sequentially minimize errors to achieve peak predictive performance.

I evaluated them using **MAE** (mean error size), **RMSE** (penalizes large errors), and **$R^2$** (proportion of variance explained). XGBoost outperformed the others with an $R^2$ of **0.9391** and a training time of **0.45 seconds**, making it the best candidate.

#### Q8: XGBoost and Random Forest had very close accuracy. Why did you ultimately select XGBoost?
**Answer:**
While Random Forest achieved a solid $R^2$ of 0.9369, it required **12.89 seconds** to train. XGBoost achieved a higher $R^2$ of **0.9391** and trained in only **0.45 seconds** — nearly **30 times faster**.
In industrial deployment scenarios where models are retrained frequently on rolling windows of sensor data, training latency is a major constraint. XGBoost's speed, paired with its built-in L1/L2 regularization to prevent overfitting, made it the superior production choice.

#### Q9: What parameters did you optimize during hyperparameter tuning, and what was the impact?
**Answer:**
I optimized key hyperparameters of XGBoost using `RandomizedSearchCV`:
*   `n_estimators`: Count of gradient boosted trees.
*   `learning_rate`: Shrinkage factor to prevent overfitting.
*   `max_depth`: Limits the depth of decision splits.
*   `subsample` & `colsample_bytree`: Ratios of rows and columns to sample for tree construction.

Tuning selected the parameters: `{'subsample': 0.7, 'n_estimators': 200, 'max_depth': 5, 'learning_rate': 0.05, 'colsample_bytree': 1.0}`, which improved the test $R^2$ to **0.939155** and reduced the RMSE to **1.9046 kWh**.

---

### 5. Deployment & Production Design

#### Q10: How does your Streamlit application handle inputs to make real-time predictions?
**Answer:**
When a user enters raw values in the UI (like a date, time, and power factors), the Streamlit app:
1.  Extracts the date and time components to compute temporal features like hour, month, day, day of week, day of year, quarter, weekend status, and number of seconds from midnight (`NSM`).
2.  Calculates the engineered features (`Total_Reactive_Power`, ratios, and differences) using the raw inputs.
3.  Assembles a 30-feature row matching the exact order and column names of the training features.
4.  Loads the pre-saved `scaler.joblib` to scale the inputs, runs the prediction through `best_model.joblib`, and returns the forecasted kWh.

#### Q11: If you deployed this model in a real factory, how would you handle model drift?
**Answer:**
Model drift occurs when the statistical properties of the target variable change over time due to changes in production lines, new machinery, or seasonal transitions.
To mitigate this, I would implement:
1.  **Continuous Monitoring:** Log prediction errors (MAE/RMSE) on actual consumption in real-time. If the error exceeds a threshold (e.g., MAE > 2.5 kWh) for a sustained period, trigger an alert.
2.  **Scheduled Retraining:** Set up an automated pipeline (e.g., using Apache Airflow or Prefect) to retrain the XGBoost model weekly on a rolling window of the last 3–6 months of data, saving the new scaler and model assets.
