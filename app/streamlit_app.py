# ============================================================
# streamlit_app.py — Interactive Web Application
# ============================================================
# PURPOSE:
# Streamlit web application providing a professional dashboard UI.
# Features:
#   - Dynamic sidebar for raw operational inputs (date/time, load settings, PF).
#   - Real-time prediction execution using the optimized best model.
#   - Financial cost calculations ($0.15/kWh rate) and CO2 impact.
#   - Diagnostic model metrics dashboard.
#   - Historical EDA visualization explorer tab.
#
# RUNNING ISSUES NOTICE:
# Run in terminal: streamlit run app/streamlit_app.py
# ============================================================

# --- Standard Library Imports ---
import os
import sys

# --- Third-Party Imports ---
import numpy as np
import pandas as pd
import streamlit as st
import joblib

# --- Add project root to Python path ---
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --- Local Imports ---
from src.utils import (
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    FIGURES_DIR,
    REPORTS_DIR,
    TARGET_COLUMN
)

# Set page configuration with a premium dark dashboard title
st.set_page_config(
    page_title="Energy Analytics Portal",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for glassmorphic containers, carbon counters, and premium theme styling
st.markdown("""
<style>
    /* Styling headers and custom container cards */
    .metric-card {
        background-color: #1e293b;
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #334155;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        margin-bottom: 15px;
    }
    .metric-title {
        color: #94a3b8;
        font-size: 0.9rem;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    .metric-value {
        color: #f8fafc;
        font-size: 2rem;
        font-weight: 700;
    }
    .metric-delta {
        font-size: 0.85rem;
        margin-top: 4px;
    }
    .success-text {
        color: #10b981;
    }
    .warning-text {
        color: #f59e0b;
    }
    .info-text {
        color: #3b82f6;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_assets():
    """Load model, scaler, encoders, and model metrics comparison files."""
    best_model_path = os.path.join(MODELS_DIR, "best_model.joblib")
    scaler_path = os.path.join(PROCESSED_DATA_DIR, "scaler.joblib")
    encoders_path = os.path.join(PROCESSED_DATA_DIR, "label_encoders.joblib")
    comparison_path = os.path.join(REPORTS_DIR, "model_comparison.csv")
    
    # Check if files exist
    if not (os.path.exists(best_model_path) and os.path.exists(scaler_path) and os.path.exists(encoders_path)):
        st.error(
            "🛑 Assets Missing: Make sure you have executed the full training pipeline.\n"
            "Run: python src/feature_engineering.py && python src/model_training.py && python src/hyperparameter_tuning.py"
        )
        st.stop()
        
    model = joblib.load(best_model_path)
    scaler = joblib.load(scaler_path)
    encoders = joblib.load(encoders_path)
    
    # Load comparison df
    if os.path.exists(comparison_path):
        comparison_df = pd.read_csv(comparison_path)
    else:
        comparison_df = None
        
    return model, scaler, encoders, comparison_df

def get_day_of_week_one_hot(day_name):
    """Generate dummy columns representation for selected Day of Week."""
    days = ["Monday", "Saturday", "Sunday", "Thursday", "Tuesday", "Wednesday"]
    return {f"Day_of_week_{d}": 1 if d == day_name else 0 for d in days}

def get_load_type_one_hot(load_type):
    """Generate dummy columns representation for selected Load Type."""
    types = ["Maximum_Load", "Medium_Load"]
    return {f"Load_Type_{t}": 1 if t == load_type else 0 for d in types}

def get_time_of_day_one_hot(hour):
    """Generate dummy columns representation for Time of Day bucket based on hour."""
    # Morning: 6-12, Afternoon: 12-17, Evening: 17-22, Night: 22-6
    if 6 <= hour < 12:
        tod = "Morning"
    elif 12 <= hour < 17:
        tod = "Afternoon"
    elif 17 <= hour < 22:
        tod = "Evening"
    else:
        tod = "Night"
        
    tods = ["Evening", "Morning", "Night"]
    return {f"Time_of_Day_{t}": 1 if t == tod else 0 for t in tods}

def build_features_row(inputs, scaler):
    """
    Constructs the 30-feature row expected by the scaler and model.
    Matches column names and order exactly.
    """
    # 1. Parse date inputs
    date_val = inputs["date"]
    time_val = inputs["time"]
    datetime_obj = pd.to_datetime(f"{date_val} {time_val}")
    
    # Extract temporal components
    hour = datetime_obj.hour
    month = datetime_obj.month
    day = datetime_obj.day
    day_of_week_idx = datetime_obj.dayofweek # 0=Mon, 6=Sun
    day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    day_name = day_names[day_of_week_idx]
    day_of_year = datetime_obj.dayofyear
    quarter = (month - 1) // 3 + 1
    is_weekend = 1 if day_of_week_idx >= 5 else 0
    nsm = hour * 3600 + datetime_obj.minute * 60 + datetime_obj.second
    
    # Derived WeekStatus
    week_status_val = 1 if is_weekend == 1 else 0
    
    # 2. Extract raw numerical features
    lagging_pf = inputs["Lagging_Current_Power_Factor"]
    leading_pf = inputs["Leading_Current_Power_Factor"]
    lagging_power = inputs["Lagging_Current_Reactive.Power_kVarh"]
    leading_power = inputs["Leading_Current_Reactive_Power_kVarh"]
    co2 = inputs["CO2(tCO2)"]
    
    # 3. Calculate engineered features (raw unscaled)
    total_reactive = lagging_power + leading_power
    pf_ratio = lagging_pf / (leading_pf + 1e-5)
    pf_diff = leading_pf - lagging_pf
    lagging_pf_ratio = lagging_power / (lagging_pf + 1e-5)
    leading_pf_ratio = leading_power / (leading_pf + 1e-5)
    
    # 4. Assemble raw inputs dictionary
    data = {
        "Lagging_Current_Reactive.Power_kVarh": lagging_power,
        "Leading_Current_Reactive_Power_kVarh": leading_power,
        "CO2(tCO2)": co2,
        "Lagging_Current_Power_Factor": lagging_pf,
        "Leading_Current_Power_Factor": leading_pf,
        "NSM": nsm,
        "WeekStatus": week_status_val,
        "Hour": hour,
        "Month": month,
        "Day": day,
        "DayOfWeek": day_of_week_idx,
        "DayOfYear": day_of_year,
        "Quarter": quarter,
        "IsWeekend": is_weekend,
        "Total_Reactive_Power": total_reactive,
        "Power_Factor_Ratio": pf_ratio,
        "Power_Factor_Difference": pf_diff,
        "Lagging_Reactive_PF_Ratio": lagging_pf_ratio,
        "Leading_Reactive_PF_Ratio": leading_pf_ratio
    }
    
    # Add Day of week dummy variables
    data.update(get_day_of_week_one_hot(day_name))
    
    # Add Load Type dummy variables
    data.update({
        "Load_Type_Maximum_Load": 1 if inputs["Load_Type"] == "Maximum_Load" else 0,
        "Load_Type_Medium_Load": 1 if inputs["Load_Type"] == "Medium_Load" else 0
    })
    
    # Add Time of Day dummy variables
    data.update(get_time_of_day_one_hot(hour))
    
    # Create DataFrame
    df_row = pd.DataFrame([data])
    
    # Ensure column order aligns exactly with scaler expectation
    expected_cols = scaler.feature_names_in_
    df_row = df_row[expected_cols]
    
    return df_row

def main():
    # Load model assets
    model, scaler, encoders, comparison_df = load_assets()
    
    # Render Application Header
    st.markdown("<h1 style='text-align: center; color: #3b82f6;'>⚡ Steel Industry Energy Analytics Portal</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #94a3b8; font-size: 1.1rem;'>Smart Energy Consumption Analytics & Forecasting Dashboard</p>", unsafe_allow_html=True)
    st.write("---")
    
    # Main Navigation Tabs
    tab_predict, tab_charts, tab_metrics = st.tabs([
        "🔮 Real-Time Prediction", 
        "📊 Historical Trends & EDA", 
        "🏆 Model Diagnostic Metrics"
    ])
    
    # ============================================================
    # TAB 1: REAL-TIME PREDICTION
    # ============================================================
    with tab_predict:
        col_inputs, col_results = st.columns([1, 1.2])
        
        with col_inputs:
            st.subheader("🛠️ Facility Operational Inputs")
            
            # Sub-columns for date/time
            c1, c2 = st.columns(2)
            with c1:
                date_input = st.date_input("Date Selection", value=pd.to_datetime("2018-06-15"))
            with c2:
                time_input = st.time_input("Interval Time", value=pd.to_datetime("12:00").time())
                
            load_type_input = st.selectbox(
                "Operational Load Intensity",
                options=["Light_Load", "Medium_Load", "Maximum_Load"]
            )
            
            st.write("---")
            st.markdown("##### 🔌 Electrical Parameters")
            
            lagging_power_pf = st.slider(
                "Lagging Power Factor (%)", 
                min_value=40.0, max_value=100.0, value=85.0, step=0.5,
                help="Electrical efficiency of inductive motors/coils. Low values indicate reactive energy losses."
            )
            
            leading_power_pf = st.slider(
                "Leading Power Factor (%)",
                min_value=40.0, max_value=100.0, value=95.0, step=0.5,
                help="Electrical efficiency of capacitive capacitors."
            )
            
            lagging_kvarh = st.number_input(
                "Lagging Reactive Power (kVarh)", 
                min_value=0.0, max_value=30.0, value=12.5, step=0.1,
                help="Inductive reactive load drawn by factory machinery."
            )
            
            leading_kvarh = st.number_input(
                "Leading Reactive Power (kVarh)",
                min_value=0.0, max_value=10.0, value=2.1, step=0.1,
                help="Capacitive reactive load."
            )
            
            co2_emission = st.number_input(
                "Grid carbon footprint proxy - CO2 (tCO2)",
                min_value=0.000, max_value=0.100, value=0.025, step=0.001,
                format="%.4f",
                help="Tons of CO2 emitted per interval."
            )
            
            # Combine all inputs
            inputs = {
                "date": date_input,
                "time": time_input,
                "Load_Type": load_type_input,
                "Lagging_Current_Power_Factor": lagging_power_pf,
                "Leading_Current_Power_Factor": leading_power_pf,
                "Lagging_Current_Reactive.Power_kVarh": lagging_kvarh,
                "Leading_Current_Reactive_Power_kVarh": leading_kvarh,
                "CO2(tCO2)": co2_emission
            }
            
        with col_results:
            st.subheader("💡 Analytical Estimations")
            
            # Execute prediction pipeline
            df_row = build_features_row(inputs, scaler)
            
            # Apply StandardScaler to all columns in the row (using scaler's order)
            expected_cols = scaler.feature_names_in_
            df_row_scaled = df_row.copy()
            df_row_scaled[expected_cols] = scaler.transform(df_row[expected_cols])
            
            # Predict consumption
            prediction = model.predict(df_row_scaled)[0]
            
            # Render predictions in glassmorphic card
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Predicted Interval Electricity Consumption</div>
                <div class="metric-value">{prediction:.2f} <span style='font-size:1.1rem; font-weight:normal;'>kWh</span></div>
                <div class="metric-delta success-text">▲ Estimation confidence range: ±1.90 kWh (RMSE: 1.90)</div>
            </div>
            """, unsafe_allow_html=True)
            
            # Cost card at $0.15/kWh rate
            cost_rate = 0.15
            estimated_cost = prediction * cost_rate
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Estimated Energy Cost (Rate: ${cost_rate:.2f}/kWh)</div>
                <div class="metric-value">${estimated_cost:.2f} <span style='font-size:1.1rem; font-weight:normal;'>USD</span></div>
                <div class="metric-delta warning-text">⚡ Avoid peak demand charges to decrease billing totals</div>
            </div>
            """, unsafe_allow_html=True)
            
            # CO2 emission intensity metrics card
            co2_intensity = co2_emission / (prediction + 1e-5) * 1000  # converted to kg CO2 / kWh
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Estimated carbon emission intensity</div>
                <div class="metric-value">{co2_intensity:.2f} <span style='font-size:1.1rem; font-weight:normal;'>kg CO₂ / kWh</span></div>
                <div class="metric-delta info-text">🌍 Green power goals target < 200 kg CO2 / MWh</div>
            </div>
            """, unsafe_allow_html=True)
            
            # Render visual details of inputs
            with st.expander("🔍 Inspect Structured Model Features Payload (30 Columns)"):
                st.write(df_row)
                st.write("Scaled features passed to model:")
                st.write(df_row_scaled)
                
    # ============================================================
    # TAB 2: HISTORICAL TRENDS & EDA
    # ============================================================
    with tab_charts:
        st.subheader("📈 Historical Exploration Visualizations")
        st.write("Browse structural consumption insights generated from historical operations.")
        
        # Categorized selectbox for visual plots
        plots = {
            "Select visualization...": None,
            "1. Correlation Heatmap": "01_correlation_heatmap.png",
            "2. Distribution of Consumption": "02_distribution_plot.png",
            "3. Consumption Boxplots (Category separation)": "03_category_boxplots.png",
            "4. Key Feature Pairplots": "04_pairplot.png",
            "5. Monthly Seasonal Patterns": "05_monthly_trends.png",
            "6. Daily Patterns (Day of Week)": "06_daily_trends.png",
            "7. Hourly Patterns (Weekday vs Weekend)": "07_hourly_trends.png",
            "8. Carbon footprint vs Electricity Consumption": "08_carbon_vs_consumption.png",
            "9. Random Forest Feature Importances": "09_feature_importances.png"
        }
        
        selected_plot = st.selectbox("Select Plot to Display", options=list(plots.keys()))
        
        if selected_plot != "Select visualization...":
            plot_file = plots[selected_plot]
            plot_path = os.path.join(FIGURES_DIR, plot_file)
            
            if os.path.exists(plot_path):
                st.image(plot_path, caption=selected_plot, use_container_width=True)
            else:
                st.error(f"Image not found at {plot_path}. Make sure to generate plots using python src/eda.py.")
                
    # ============================================================
    # TAB 3: MODEL DIAGNOSTIC METRICS
    # ============================================================
    with tab_metrics:
        st.subheader("🏆 Model Diagnostic & Performance Comparison")
        
        if comparison_df is not None:
            # Display comparison data table
            st.dataframe(comparison_df.style.highlight_max(subset=["R2 Score"], color="#1e3a8a"), use_container_width=True)
            
            # Show diagnostic plots from reports
            st.write("---")
            st.markdown("#### 🔬 Regression Diagnostic Visualizations")
            
            c_comp, c_diag = st.columns(2)
            with c_comp:
                comparison_img = os.path.join(FIGURES_DIR, "10_model_comparison_bar.png")
                if os.path.exists(comparison_img):
                    st.image(comparison_img, caption="R2 and RMSE Comparison", use_container_width=True)
            with c_diag:
                diag_img = os.path.join(FIGURES_DIR, "11_actual_vs_predicted.png")
                if os.path.exists(diag_img):
                    st.image(diag_img, caption="Actual vs Predicted Usage", use_container_width=True)
        else:
            st.warning("Comparison metrics table (model_comparison.csv) is missing. Please run model training first.")

if __name__ == "__main__":
    main()
