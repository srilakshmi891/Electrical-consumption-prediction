# ============================================================
# feature_engineering.py — Feature Creation & Enrichment
# ============================================================
# PURPOSE:
# Performs feature engineering on the cleaned dataset to expose
# patterns to the machine learning models.
#
# Created Features:
#   1. Temporal Features: Hour, Month, Day, DayOfWeek, DayOfYear,
#      Quarter, IsWeekend.
#   2. Time of Day Buckets: Morning, Afternoon, Evening, Night.
#   3. Domain-Specific Features:
#      - Total Reactive Power (Lagging + Leading)
#      - Power Factor Ratio (Lagging PF / Leading PF)
#      - CO2 Intensity Proxy (CO2 / Active Power Usage)
#   4. Interaction Features:
#      - Active Power * Lagging Power Factor
#
# This script integrates with the cleaning steps from
# src.data_preprocessing, encodes and scales all columns (including
# the new engineered features), and saves the final dataset.
#
# USAGE:
#   python src/feature_engineering.py
#
# OUTPUT:
#   data/processed/processed_data.csv (updated with engineered features)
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
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    TARGET_COLUMN,
    RANDOM_STATE,
    print_section_header,
    print_dataframe_summary,
    save_dataframe,
    ensure_directories_exist
)
from src.data_loader import load_data
from src.data_preprocessing import (
    handle_missing_values,
    remove_duplicates,
    treat_outliers,
    encode_categorical_variables,
    scale_numerical_features,
    generate_preprocessing_report
)

def engineer_features(df):
    """
    Engineer new features from the raw/cleaned columns.
    
    This function operates on raw unscaled values so that mathematical
    relationships (ratios, sums) maintain their physical meaning.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Cleaned, unscaled dataset.
        
    Returns:
    --------
    pd.DataFrame
        Dataset with engineered features added.
    """
    print_section_header("Step 4: Feature Engineering")
    df_feat = df.copy()
    
    # Ensure the date column is in datetime format
    df_feat["date"] = pd.to_datetime(df_feat["date"])
    
    # ─────────────────────────────────────────────────────────
    # 1. Temporal Features Extraction
    # ─────────────────────────────────────────────────────────
    print("  Creating Temporal Features...")
    df_feat["Hour"] = df_feat["date"].dt.hour
    df_feat["Month"] = df_feat["date"].dt.month
    df_feat["Day"] = df_feat["date"].dt.day
    df_feat["DayOfWeek"] = df_feat["date"].dt.dayofweek # 0=Monday, 6=Sunday
    df_feat["DayOfYear"] = df_feat["date"].dt.dayofyear
    df_feat["Quarter"] = df_feat["date"].dt.quarter
    
    # IsWeekend flag (1 if Saturday or Sunday, else 0)
    df_feat["IsWeekend"] = df_feat["DayOfWeek"].apply(lambda x: 1 if x >= 5 else 0)
    
    print("    - Extracted: Hour, Month, Day, DayOfWeek, DayOfYear, Quarter, IsWeekend")
    
    # ─────────────────────────────────────────────────────────
    # 2. Time of Day Buckets (Categorical)
    # ─────────────────────────────────────────────────────────
    print("\n  Creating Time of Day Buckets...")
    # Categorize hours into operational shifts/periods
    # Morning: 6 AM to 12 PM
    # Afternoon: 12 PM to 5 PM (17:00)
    # Evening: 5 PM to 10 PM (22:00)
    # Night: 10 PM to 6 AM
    
    def get_time_of_day(hour):
        if 6 <= hour < 12:
            return "Morning"
        elif 12 <= hour < 17:
            return "Afternoon"
        elif 17 <= hour < 22:
            return "Evening"
        else:
            return "Night"
            
    df_feat["Time_of_Day"] = df_feat["Hour"].apply(get_time_of_day)
    print("    - Created 'Time_of_Day' classification")
    
    # ─────────────────────────────────────────────────────────
    # 3. Domain-Specific Features
    # ─────────────────────────────────────────────────────────
    print("\n  Creating Domain-Specific Power Features...")
    
    # A. Total Reactive Power (kVarh)
    # Total reactive load on the system is the sum of inductive (lagging)
    # and capacitive (leading) reactive power.
    df_feat["Total_Reactive_Power"] = (
        df_feat["Lagging_Current_Reactive.Power_kVarh"] + 
        df_feat["Leading_Current_Reactive_Power_kVarh"]
    )
    print("    - Created 'Total_Reactive_Power' (Lagging + Leading)")
    
    # B. Power Factor Ratio
    # Compares lagging current power factor against leading current power factor.
    # To avoid division by zero, we add a tiny epsilon (1e-5).
    df_feat["Power_Factor_Ratio"] = (
        df_feat["Lagging_Current_Power_Factor"] / 
        (df_feat["Leading_Current_Power_Factor"] + 1e-5)
    )
    print("    - Created 'Power_Factor_Ratio' (Lagging PF / Leading PF)")
    
    # C. Power Factor Difference
    # Difference between leading and lagging power factor efficiency.
    df_feat["Power_Factor_Difference"] = (
        df_feat["Leading_Current_Power_Factor"] - 
        df_feat["Lagging_Current_Power_Factor"]
    )
    print("    - Created 'Power_Factor_Difference'")
    
    # ─────────────────────────────────────────────────────────
    # 4. Interaction Features
    # ─────────────────────────────────────────────────────────
    print("\n  Creating Interaction Features...")
    # Ratio of lagging reactive power to lagging power factor
    df_feat["Lagging_Reactive_PF_Ratio"] = (
        df_feat["Lagging_Current_Reactive.Power_kVarh"] / 
        (df_feat["Lagging_Current_Power_Factor"] + 1e-5)
    )
    # Ratio of leading reactive power to leading power factor
    df_feat["Leading_Reactive_PF_Ratio"] = (
        df_feat["Leading_Current_Reactive_Power_kVarh"] / 
        (df_feat["Leading_Current_Power_Factor"] + 1e-5)
    )
    print("    - Created 'Lagging_Reactive_PF_Ratio' and 'Leading_Reactive_PF_Ratio'")
    
    return df_feat

def run_feature_engineering_pipeline():
    """
    Orchestrate the entire pipeline:
    1. Load raw data
    2. Apply cleaning (missing values, duplicates, outliers)
    3. Apply feature engineering
    4. Encode categorical variables (including new ones like Time_of_Day)
    5. Scale numerical features (including new ones)
    6. Save final results and update reports
    """
    print_section_header("Feature Engineering Pipeline")
    
    # Ensure directories exist
    ensure_directories_exist()
    
    # 1. Load Raw Data
    df_raw = load_data()
    df_report_original = df_raw.copy()
    
    # 2. Preprocess / Clean
    df_clean = handle_missing_values(df_raw)
    df_clean = remove_duplicates(df_clean)
    df_clean = treat_outliers(df_clean)
    
    # 3. Engineer Features
    df_engineered = engineer_features(df_clean)
    
    # 4. Categorical Encoding
    # Update categorical columns list to include our new Time_of_Day feature
    categorical_cols_to_encode = ["WeekStatus", "Day_of_week", "Load_Type", "Time_of_Day"]
    
    # Temporarily override src.data_preprocessing's CATEGORICAL_COLUMNS
    # to include 'Time_of_Day'
    import src.data_preprocessing as dp
    old_cat_cols = dp.CATEGORICAL_COLUMNS
    dp.CATEGORICAL_COLUMNS = categorical_cols_to_encode
    
    df_encoded, label_encoders = encode_categorical_variables(df_engineered)
    
    # Restore the original list
    dp.CATEGORICAL_COLUMNS = old_cat_cols
    
    # 5. Scale Numerical Features (all numerical features except target and date)
    df_final, scaler = scale_numerical_features(df_encoded)
    
    # 6. Save outputs
    print_section_header("Saving Engineered Dataset & Encoders")
    
    # Save the processed dataset
    output_path = os.path.join(PROCESSED_DATA_DIR, "processed_data.csv")
    save_dataframe(df_final, output_path, description="Engineered and Scaled Dataset")
    
    # Save the report
    report_path = os.path.join(PROCESSED_DATA_DIR, "preprocessing_report.txt")
    generate_preprocessing_report(df_report_original, df_final, report_path)
    
    # Save scaler and label encoders
    scaler_path = os.path.join(PROCESSED_DATA_DIR, "scaler.joblib")
    joblib.dump(scaler, scaler_path)
    print(f"  Scaler saved: {scaler_path}")
    
    encoders_path = os.path.join(PROCESSED_DATA_DIR, "label_encoders.joblib")
    joblib.dump(label_encoders, encoders_path)
    print(f"  Label encoders saved: {encoders_path}")
    
    print_section_header("Feature Engineering Complete")
    print(f"  Total records: {df_final.shape[0]:,}")
    print(f"  Total columns: {df_final.shape[1]}")
    print(f"  Next Step: Run eda.py for data visualizations")
    
    print_dataframe_summary(df_final, name="Final Feature Engineered Dataset")
    
    return df_final

if __name__ == "__main__":
    run_feature_engineering_pipeline()
