# ============================================================
# export_dashboard_data.py — Power BI Data Export
# ============================================================
# PURPOSE:
# Generates a clean dataset with real physical units for Power BI dashboard design.
# Runs predictions using the final optimized best model (best_model.joblib),
# appends them as a new column "Predicted_Usage_kWh" to the unscaled clean dataset,
# and saves the results to dashboard/dashboard_data.csv.
#
# USAGE:
#   python src/export_dashboard_data.py
# ============================================================

# --- Standard Library Imports ---
import os
import sys

# --- Third-Party Imports ---
import numpy as np
import pandas as pd
import joblib

# --- Add project root to Python path ---
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --- Local Imports ---
from src.utils import (
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    DASHBOARD_DIR,
    MODELS_DIR,
    TARGET_COLUMN,
    print_section_header,
    ensure_directories_exist
)
from src.data_loader import load_data
from src.data_preprocessing import handle_missing_values, remove_duplicates, treat_outliers
from src.feature_engineering import engineer_features

def generate_dashboard_data():
    """Generates the clean dataset with appended model predictions for Power BI."""
    print_section_header("Step 10: Exporting Power BI Data")
    
    # 1. Load raw data and apply cleaning & feature engineering (unscaled)
    df_raw = load_data()
    df_clean = handle_missing_values(df_raw)
    df_clean = remove_duplicates(df_clean)
    df_clean = treat_outliers(df_clean)
    df_feat = engineer_features(df_clean)
    
    # Preserve date column before scaling/prediction
    dates = df_feat["date"].copy()
    
    # 2. Prepare features for prediction (matching scaler and model expectations)
    # We load the scaler to transform the dataset first
    scaler_path = os.path.join(PROCESSED_DATA_DIR, "scaler.joblib")
    encoders_path = os.path.join(PROCESSED_DATA_DIR, "label_encoders.joblib")
    best_model_path = os.path.join(MODELS_DIR, "best_model.joblib")
    
    if not (os.path.exists(scaler_path) and os.path.exists(best_model_path)):
        raise FileNotFoundError("Missing scaler or model files. Run the full training pipeline first.")
        
    scaler = joblib.load(scaler_path)
    model = joblib.load(best_model_path)
    
    # Apply encoding steps matching training pipeline
    # Update categorical columns list to include our engineered Time_of_Day feature
    import src.data_preprocessing as dp
    old_cat_cols = dp.CATEGORICAL_COLUMNS
    dp.CATEGORICAL_COLUMNS = ["WeekStatus", "Day_of_week", "Load_Type", "Time_of_Day"]
    
    from src.data_preprocessing import encode_categorical_variables, scale_numerical_features
    df_encoded, _ = encode_categorical_variables(df_feat)
    
    # Restore the original list
    dp.CATEGORICAL_COLUMNS = old_cat_cols
    
    # Isolate training features
    features_to_drop = [TARGET_COLUMN, "date"]
    if "Time_of_Day" in df_encoded.columns:
        features_to_drop.append("Time_of_Day")
        
    X = df_encoded.drop(columns=features_to_drop)
    
    # Ensure column order matches exactly what scaler expects
    expected_cols = scaler.feature_names_in_
    X = X[expected_cols]
    
    # Scale features
    X_scaled = X.copy()
    X_scaled[expected_cols] = scaler.transform(X[expected_cols])
    
    # 3. Generate predictions
    print("\n🔮 Generating consumption predictions on the entire dataset...")
    y_pred = model.predict(X_scaled)
    
    # 4. Construct unscaled dashboard dataset
    # We append the predictions and calculated metrics as clean, unscaled columns
    df_dashboard = df_feat.copy()
    df_dashboard["Predicted_Usage_kWh"] = np.round(y_pred, 2)
    df_dashboard["Prediction_Error"] = np.round(df_dashboard["Usage_kWh"] - df_dashboard["Predicted_Usage_kWh"], 4)
    df_dashboard["Absolute_Error"] = np.abs(df_dashboard["Prediction_Error"])
    
    # Financial indicators
    cost_rate = 0.15  # Cost rate per kWh in USD
    df_dashboard["Actual_Cost_USD"] = np.round(df_dashboard["Usage_kWh"] * cost_rate, 2)
    df_dashboard["Predicted_Cost_USD"] = np.round(df_dashboard["Predicted_Usage_kWh"] * cost_rate, 2)
    
    # Verify no target leakage columns are added or kept in visual categories
    df_dashboard["Time_of_Day"] = df_dashboard["Hour"].apply(
        lambda h: "Morning" if 6 <= h < 12 else "Afternoon" if 12 <= h < 17 else "Evening" if 17 <= h < 22 else "Night"
    )
    
    # Format date to a standard clean ISO format string for Power BI automatic parsing
    df_dashboard["date"] = df_dashboard["date"].dt.strftime("%Y-%m-%d %H:%M:%S")
    
    # Ensure dashboard folder exists
    ensure_directories_exist()
    
    # Save dashboard data CSV
    output_path = os.path.join(DASHBOARD_DIR, "dashboard_data.csv")
    df_dashboard.to_csv(output_path, index=False)
    
    print(f"\n💾 Power BI Dashboard CSV saved successfully: {output_path}")
    print(f"   Shape: {df_dashboard.shape[0]:,} rows x {df_dashboard.shape[1]} columns")
    print(f"   Variables exported:")
    for col in df_dashboard.columns:
        print(f"     - {col}")
        
    return df_dashboard

if __name__ == "__main__":
    generate_dashboard_data()
