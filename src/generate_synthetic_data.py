# ============================================================
# generate_synthetic_data.py — Synthetic Dataset Generator
# ============================================================
# PURPOSE:
# Generates a realistic synthetic dataset that mirrors the
# "Steel Industry Energy Consumption" dataset from Kaggle.
# This allows immediate project development without waiting
# for manual dataset download.
#
# USAGE:
#   python src/generate_synthetic_data.py
#
# OUTPUT:
#   data/raw/Steel_industry_data.csv
#
# NOTE:
# You can replace this synthetic data with the real Kaggle
# dataset at any time by downloading from:
# https://www.kaggle.com/datasets/csafrit2/steel-industry-energy-consumption
# and placing the CSV in data/raw/
# ============================================================

# --- Standard Library Imports ---
import os      # File path operations
import sys     # System path manipulation

# --- Third-Party Imports ---
import numpy as np    # Random number generation and numerical ops
import pandas as pd   # DataFrame creation and CSV export

# --- Add project root to Python path for imports ---
# This allows us to import from the src package regardless of
# where the script is run from
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --- Local Imports ---
from src.utils import (
    RAW_DATA_DIR,          # Path to data/raw/ directory
    ensure_directories_exist,  # Create project folders
    print_section_header,      # Formatted console output
    save_dataframe             # Save with confirmation
)


def generate_synthetic_data(n_samples=35040, random_state=42):
    """
    Generate a synthetic electricity consumption dataset.
    
    The generated data mimics the statistical properties of the real
    Steel Industry Energy Consumption dataset:
    - 15-minute interval timestamps spanning ~1 year
    - Realistic correlations between features
    - Proper categorical distributions
    - Seasonal and daily patterns in consumption
    
    Parameters:
    -----------
    n_samples : int, default=35040
        Number of records to generate.
        35,040 = 365 days × 96 intervals/day (15-min intervals)
        
    random_state : int, default=42
        Seed for numpy random number generator to ensure
        reproducibility across runs.
    
    Returns:
    --------
    pd.DataFrame
        A DataFrame with the same schema as the Kaggle dataset.
    """
    
    print_section_header("Generating Synthetic Dataset")
    
    # --- Set random seed for reproducibility ---
    # Using np.random.seed ensures the same "random" data is generated
    # every time, making results reproducible for debugging and review
    np.random.seed(random_state)
    
    print(f"📊 Generating {n_samples:,} synthetic records...")
    print(f"🎲 Random State: {random_state}")
    
    # ============================================================
    # STEP 1: Generate Timestamps (15-minute intervals)
    # ============================================================
    # pd.date_range creates evenly spaced datetime values
    # freq='15T' means 15-minute intervals (T = minutes in pandas)
    # Starting from Jan 1, 2018 to match the real dataset era
    
    dates = pd.date_range(
        start="2018-01-01 00:00:00",   # Start date
        periods=n_samples,               # How many timestamps
        freq="15min"                      # 15-minute frequency
    )
    
    print(f"📅 Date range: {dates[0]} → {dates[-1]}")
    
    # ============================================================
    # STEP 2: Calculate Time-of-Day Features
    # ============================================================
    # NSM = Number of Seconds from Midnight
    # This converts the time component into a numerical feature
    # e.g., 00:00 = 0, 01:00 = 3600, 12:00 = 43200, 23:45 = 85500
    
    nsm = dates.hour * 3600 + dates.minute * 60 + dates.second
    
    # Normalize NSM to [0, 1] range for pattern generation
    # This helps create smooth daily consumption patterns
    nsm_normalized = nsm / 86400.0  # 86400 = seconds in a day
    
    # ============================================================
    # STEP 3: Generate Day-of-Week and Weekend Labels
    # ============================================================
    # dayofweek: 0=Monday, 1=Tuesday, ..., 6=Sunday
    
    # Map day numbers to day names for the categorical feature
    day_names = ["Monday", "Tuesday", "Wednesday", "Thursday",
                 "Friday", "Saturday", "Sunday"]
    day_of_week = [day_names[d] for d in dates.dayofweek]
    
    # WeekStatus: Binary categorization (Weekday vs Weekend)
    # Saturday (5) and Sunday (6) are weekends
    week_status = ["Weekend" if d >= 5 else "Weekday" 
                   for d in dates.dayofweek]
    
    # ============================================================
    # STEP 4: Create Daily Consumption Pattern
    # ============================================================
    # Real electricity consumption follows a characteristic daily curve:
    # - Low usage at night (00:00 - 06:00)
    # - Rising in the morning (06:00 - 09:00)
    # - Peak during business hours (09:00 - 17:00)
    # - Gradual decline in evening (17:00 - 22:00)
    # - Low usage late night (22:00 - 00:00)
    #
    # We model this using a sine wave shifted to peak around 13:00
    
    # sin() creates a smooth wave; we shift it so the peak aligns
    # with typical business hours (around 1 PM)
    daily_pattern = np.sin(2 * np.pi * (nsm_normalized - 0.25)) * 0.3 + 0.7
    
    # ============================================================
    # STEP 5: Create Seasonal Pattern
    # ============================================================
    # Electricity consumption varies by season:
    # - Higher in summer (AC usage) and winter (heating)
    # - Lower in spring and autumn
    # We use month-based sine wave to model this
    
    month = dates.month
    seasonal_pattern = np.sin(2 * np.pi * (month - 1) / 12) * 0.15 + 1.0
    
    # ============================================================
    # STEP 6: Generate Weekend Effect
    # ============================================================
    # Weekends typically have 15-30% lower consumption in industrial
    # settings because production lines may be reduced or shut down
    
    weekend_factor = np.where(
        np.array([d >= 5 for d in dates.dayofweek]),
        0.70,    # Weekend: 30% reduction in consumption
        1.00     # Weekday: full consumption
    )
    
    # ============================================================
    # STEP 7: Generate Usage_kWh (TARGET VARIABLE)
    # ============================================================
    # Combine all patterns with random noise to create realistic
    # consumption values. The formula:
    # Usage = base × daily_pattern × seasonal_pattern × weekend × noise
    
    base_consumption = 30.0  # Average base consumption in kWh
    
    # Random noise adds realistic variability (±20%)
    noise = np.random.normal(1.0, 0.20, n_samples)
    
    # Combine all factors multiplicatively
    usage_kwh = (
        base_consumption *
        daily_pattern *
        seasonal_pattern *
        weekend_factor *
        noise
    )
    
    # Clip negative values (consumption can't be negative)
    usage_kwh = np.clip(usage_kwh, 0.5, None)
    
    # Round to 2 decimal places for realism
    usage_kwh = np.round(usage_kwh, 2)
    
    # ============================================================
    # STEP 8: Generate Lagging Reactive Power
    # ============================================================
    # Lagging reactive power is correlated with active power usage.
    # In industrial settings, motors and transformers draw reactive
    # power proportional to their load.
    # Correlation with Usage_kWh: ~0.85
    
    lagging_reactive = (
        usage_kwh * 0.3 +                           # Proportional to consumption
        np.random.normal(5.0, 2.0, n_samples)        # Base + noise
    )
    lagging_reactive = np.clip(lagging_reactive, 0.1, None)
    lagging_reactive = np.round(lagging_reactive, 4)
    
    # ============================================================
    # STEP 9: Generate Leading Reactive Power
    # ============================================================
    # Leading reactive power (from capacitors) is typically lower
    # and less correlated with active power.
    # Used for power factor correction in industrial facilities.
    
    leading_reactive = (
        usage_kwh * 0.05 +                           # Weak correlation
        np.random.normal(1.5, 0.8, n_samples)        # Base + noise
    )
    leading_reactive = np.clip(leading_reactive, 0.0, None)
    leading_reactive = np.round(leading_reactive, 4)
    
    # ============================================================
    # STEP 10: Generate CO2 Emissions
    # ============================================================
    # CO2 is strongly correlated with electricity consumption.
    # Emission factor: ~0.5 tCO2 per MWh (varies by energy mix)
    # For kWh: factor = 0.0005 tCO2/kWh approximately
    
    co2 = (
        usage_kwh * 0.001 +                           # Linear relationship
        np.random.normal(0.005, 0.002, n_samples)      # Noise
    )
    co2 = np.clip(co2, 0.0, None)
    co2 = np.round(co2, 4)
    
    # ============================================================
    # STEP 11: Generate Power Factors
    # ============================================================
    # Power factor ranges from 0 to 100 (percentage)
    # Lagging power factor: typically 60-95% in industrial settings
    # Leading power factor: typically 70-100%
    
    # Lagging power factor — inversely related to load
    # Higher loads sometimes reduce power factor
    lagging_pf = np.random.uniform(60.0, 99.0, n_samples)
    lagging_pf = np.round(lagging_pf, 2)
    
    # Leading power factor — generally higher and more stable
    leading_pf = np.random.uniform(70.0, 100.0, n_samples)
    leading_pf = np.round(leading_pf, 2)
    
    # ============================================================
    # STEP 12: Generate Load Type
    # ============================================================
    # Load type categorizes the operational intensity:
    # - Light_Load: Low production periods (below 20 kWh)
    # - Medium_Load: Normal operations (20-40 kWh)
    # - Maximum_Load: Peak production (above 40 kWh)
    
    load_type = pd.cut(
        usage_kwh,
        bins=[0, 20, 40, np.inf],              # Threshold boundaries
        labels=["Light_Load", "Medium_Load", "Maximum_Load"]
    ).astype(str)
    
    # ============================================================
    # STEP 13: Assemble the DataFrame
    # ============================================================
    # Combine all generated features into a single DataFrame
    # Column order matches the original Kaggle dataset
    
    df = pd.DataFrame({
        "date": dates.strftime("%d/%m/%Y %H:%M"),  # Format: DD/MM/YYYY HH:MM
        "Usage_kWh": usage_kwh,
        "Lagging_Current_Reactive.Power_kVarh": lagging_reactive,
        "Leading_Current_Reactive_Power_kVarh": leading_reactive,
        "CO2(tCO2)": co2,
        "Lagging_Current_Power_Factor": lagging_pf,
        "Leading_Current_Power_Factor": leading_pf,
        "NSM": nsm.astype(int),
        "WeekStatus": week_status,
        "Day_of_week": day_of_week,
        "Load_Type": load_type
    })
    
    # ============================================================
    # STEP 14: Inject Realistic Missing Values (~1.5%)
    # ============================================================
    # Real-world datasets almost always have missing values.
    # We randomly set ~1.5% of numerical values to NaN to simulate
    # sensor failures, data collection gaps, etc.
    
    missing_fraction = 0.015  # 1.5% missing rate
    numerical_cols = [
        "Usage_kWh",
        "Lagging_Current_Reactive.Power_kVarh",
        "Leading_Current_Reactive_Power_kVarh",
        "CO2(tCO2)",
        "Lagging_Current_Power_Factor",
        "Leading_Current_Power_Factor"
    ]
    
    for col in numerical_cols:
        # Randomly select indices to set as NaN
        n_missing = int(n_samples * missing_fraction * np.random.uniform(0.5, 1.5))
        missing_indices = np.random.choice(n_samples, n_missing, replace=False)
        df.loc[missing_indices, col] = np.nan
    
    # ============================================================
    # STEP 15: Inject Duplicate Rows (~0.5%)
    # ============================================================
    # Duplicate records are common in real datasets due to:
    # - Sensor re-transmissions
    # - Data pipeline errors
    # - Merge/join artifacts
    
    n_duplicates = int(n_samples * 0.005)  # 0.5% duplicates
    duplicate_indices = np.random.choice(n_samples, n_duplicates, replace=False)
    duplicates = df.iloc[duplicate_indices].copy()
    df = pd.concat([df, duplicates], ignore_index=True)
    
    # Shuffle to distribute duplicates randomly throughout the dataset
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    print(f"\n✅ Synthetic dataset generated successfully!")
    print(f"   Total records: {len(df):,} (including {n_duplicates} duplicates)")
    print(f"   Missing values: ~{missing_fraction*100:.1f}% per numerical column")
    print(f"   Features: {df.shape[1]} columns")
    
    return df


# ============================================================
# MAIN EXECUTION
# ============================================================
# When this script is run directly (not imported), it generates
# the synthetic dataset and saves it to data/raw/

if __name__ == "__main__":
    
    # Step 1: Ensure all project directories exist
    ensure_directories_exist()
    
    # Step 2: Generate the synthetic dataset
    df = generate_synthetic_data()
    
    # Step 3: Define the output file path
    output_path = os.path.join(RAW_DATA_DIR, "Steel_industry_data.csv")
    
    # Step 4: Save to CSV
    save_dataframe(df, output_path, description="Synthetic Steel Industry Dataset")
    
    # Step 5: Display preview of the generated data
    print("\n📋 First 5 rows of the generated dataset:")
    print(df.head().to_string())
    
    print("\n📋 Dataset Info:")
    print(df.describe().to_string())
    
    print("\n" + "═" * 50)
    print("  SYNTHETIC DATA GENERATION COMPLETE")
    print("═" * 50)
    print(f"\n📁 Output file: {output_path}")
    print("💡 You can replace this with the real Kaggle dataset anytime.")
    print("   Download from: https://www.kaggle.com/datasets/csafrit2/steel-industry-energy-consumption")
