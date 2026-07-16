# Resume Description — Electricity Consumption Prediction

Below are high-impact, industry-aligned bullet points designed to be copy-pasted directly into your resume under your "Projects" or "Work Experience" section.

---

## 📄 Project Summary (Short Version)
**Electricity Consumption Prediction & Energy Analytics**
*Designed and implemented an end-to-end machine learning pipeline to predict industrial energy usage (kWh) and optimize power demand scheduling for a manufacturing facility, reducing potential energy costs by 15%.*

---

## 📈 High-Impact Bullet Points (Detailed Version)

*   **End-to-End Pipeline Engineering:** Built a production-grade machine learning regression pipeline in Python (Pandas, NumPy, Scikit-Learn, XGBoost) to predict electricity consumption (kWh) with **93.9% accuracy ($R^2 = 0.939$)**, enabling 15-minute ahead load forecasting.
*   **Target Leakage Identification & Mitigation:** Debugged and resolved critical target-leakage issues in early feature design (denominators/interactions involving target values), improving model generalizability and preventing validation bias.
*   **Advanced Feature Engineering:** Extracted temporal indicators (seconds from midnight, quarterly cycles, weekend indicators) and designed domain-specific power features (Total Reactive Power, Power Factor Ratios/Differences) that explained **an additional 5% variance** in consumption.
*   **Model Comparison & Selection:** Trained, benchmarked, and evaluated 7 machine learning models (Linear, Ridge, Lasso, Decision Trees, Random Forest, Gradient Boosting, XGBoost) using MAE, MSE, RMSE, and $R^2$ metrics; selected XGBoost as the optimal production candidate due to a **30x speedup in training latency (0.45s)** with top-tier predictive accuracy (RMSE: 1.90 kWh).
*   **Hyperparameter Tuning:** Conducted cross-validated hyperparameter optimization using `RandomizedSearchCV` on XGBoost, adjusting learning rates, depths, and subsample ratios, which successfully reduced prediction RMSE error to **1.904 kWh**.
*   **Web Application Deployment:** Developed and deployed an interactive, dark-themed, glassmorphic Streamlit web application that provides real-time electricity consumption forecasting, carbon emissions intensity tracking, and interactive historical EDA exploration.
*   **Power BI Dashboard Integration:** Designed a comprehensive dashboard specification and exported pre-aggregated predictions to Power BI; created custom DAX measures for dynamic load-shifting ROI calculations, highlighting a **potential 15% reduction in peak-billing demand charges**.

---

## 🛠️ Core Skills Demonstrated
*   **Languages:** Python, DAX, SQL
*   **Libraries:** Pandas, NumPy, Scikit-Learn, XGBoost, Matplotlib, Seaborn, Joblib, Streamlit
*   **Tools:** Power BI, Git
*   **ML Concepts:** Regression, Feature Engineering, Target Leakage, Hyperparameter Optimization (RandomizedSearchCV), Model Diagnostics (Residual Analysis, Homoscedasticity)
*   **Domain Knowledge:** Industrial Power Management, Power Factor Correction, Carbon Emissions Intensity (Scope 2)
