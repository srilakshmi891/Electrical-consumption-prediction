# ============================================================
# data_loader.py — Data Loading & Validation Module
# ============================================================
# PURPOSE:
# Load the Steel Industry Energy Consumption dataset from CSV,
# parse datetime columns, validate data integrity, and provide
# a clean DataFrame for downstream processing.
#
# USAGE:
#   from src.data_loader import load_data
#   df = load_data()
#
# This module can also be run directly:
#   python src/data_loader.py
# ============================================================

# --- Standard Library Imports ---
import os      # File path operations
import sys     # System path manipulation

# --- Third-Party Imports ---
import numpy as np    # Numerical operations
import pandas as pd   # Data manipulation and CSV reading

# --- Add project root to Python path ---
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --- Local Imports ---
from src.utils import (
    RAW_DATA_DIR,              # Path to data/raw/ directory
    TARGET_COLUMN,             # "Usage_kWh" — what we predict
    CATEGORICAL_COLUMNS,       # Categorical feature names
    NUMERICAL_COLUMNS,         # Numerical feature names
    print_section_header,      # Formatted console headers
    print_dataframe_summary,   # Quick DataFrame inspection
    ensure_directories_exist   # Create project folders
)


# ============================================================
# FEATURE DOCUMENTATION
# ============================================================
# A dictionary containing detailed explanations of every feature
# in the dataset. Used for documentation and display purposes.

FEATURE_DESCRIPTIONS = {
    "date": {
        "description": "Timestamp of the energy measurement",
        "type": "Datetime",
        "unit": "DD/MM/YYYY HH:MM",
        "detail": (
            "Each record represents a 15-minute interval reading from "
            "the steel industry facility's energy monitoring system. "
            "The timestamp enables temporal analysis including hourly, "
            "daily, monthly, and seasonal consumption patterns."
        )
    },
    "Usage_kWh": {
        "description": "Electricity consumption (TARGET VARIABLE)",
        "type": "Float",
        "unit": "Kilowatt-hours (kWh)",
        "detail": (
            "The amount of electrical energy consumed during the 15-minute "
            "interval. This is our prediction target. 1 kWh = energy used "
            "by a 1,000-watt appliance running for one hour. In industrial "
            "settings, this ranges from a few kWh (light load) to 50+ kWh "
            "(maximum load)."
        )
    },
    "Lagging_Current_Reactive.Power_kVarh": {
        "description": "Lagging reactive power consumption",
        "type": "Float",
        "unit": "Kilovolt-ampere reactive hours (kVArh)",
        "detail": (
            "Reactive power drawn by inductive loads such as electric motors, "
            "transformers, and induction furnaces — all common in steel "
            "manufacturing. Lagging reactive power indicates the motor/transformer "
            "load is consuming power that oscillates between the source and load "
            "without doing useful work. High values indicate heavy machinery usage."
        )
    },
    "Leading_Current_Reactive_Power_kVarh": {
        "description": "Leading reactive power consumption",
        "type": "Float",
        "unit": "Kilovolt-ampere reactive hours (kVArh)",
        "detail": (
            "Reactive power from capacitive loads or power factor correction "
            "capacitors. In industrial facilities, capacitor banks are installed "
            "to offset lagging reactive power and improve overall power factor. "
            "Leading reactive power is typically lower than lagging."
        )
    },
    "CO2(tCO2)": {
        "description": "Carbon dioxide emissions",
        "type": "Float",
        "unit": "Metric tons of CO2 (tCO2)",
        "detail": (
            "The amount of CO2 emitted as a result of electricity consumption. "
            "This is derived from the energy source's emission factor. For example, "
            "coal-heavy grids produce ~0.9 tCO2/MWh, while renewable-heavy grids "
            "produce <0.1 tCO2/MWh. This feature is strongly correlated with "
            "Usage_kWh and is crucial for carbon footprint analysis."
        )
    },
    "Lagging_Current_Power_Factor": {
        "description": "Power factor for lagging (inductive) loads",
        "type": "Float",
        "unit": "Percentage (%)",
        "detail": (
            "Power factor measures the efficiency of electrical power usage. "
            "A power factor of 100% means all power delivered is used for "
            "productive work. Industrial facilities typically operate between "
            "60-95%. Low power factor results in higher electricity bills and "
            "wasted energy. Utilities may penalize factories with PF below 85%."
        )
    },
    "Leading_Current_Power_Factor": {
        "description": "Power factor for leading (capacitive) loads",
        "type": "Float",
        "unit": "Percentage (%)",
        "detail": (
            "The efficiency ratio for capacitive loads. Leading power factor "
            "occurs when the current leads the voltage, typically caused by "
            "over-compensation with capacitor banks or lightly loaded synchronous "
            "motors. Generally ranges from 70-100% in industrial settings."
        )
    },
    "NSM": {
        "description": "Number of Seconds from Midnight",
        "type": "Integer",
        "unit": "Seconds (0 to 86,400)",
        "detail": (
            "A numerical representation of the time of day. Midnight = 0, "
            "6:00 AM = 21,600, Noon = 43,200, 6:00 PM = 64,800. This feature "
            "captures the daily consumption cycle: low at night, rising in "
            "morning, peak during work hours, declining in evening. Used instead "
            "of hour/minute for finer granularity."
        )
    },
    "WeekStatus": {
        "description": "Weekday or Weekend indicator",
        "type": "Categorical",
        "unit": "Weekday / Weekend",
        "detail": (
            "Binary categorical variable indicating whether the measurement "
            "was taken on a working day (Monday-Friday) or weekend (Saturday-Sunday). "
            "Industrial consumption typically drops 15-30% on weekends due to "
            "reduced production schedules."
        )
    },
    "Day_of_week": {
        "description": "Day of the week",
        "type": "Categorical",
        "unit": "Monday through Sunday",
        "detail": (
            "The specific day of the week. Provides more granularity than "
            "WeekStatus. Useful for identifying day-specific patterns, such as "
            "Monday ramp-up after weekend shutdown, or Friday wind-down before "
            "weekend. Some facilities have different production schedules for "
            "different days."
        )
    },
    "Load_Type": {
        "description": "Operational load classification",
        "type": "Categorical",
        "unit": "Light_Load / Medium_Load / Maximum_Load",
        "detail": (
            "Categorizes the operational intensity of the facility: "
            "Light_Load = minimal production (maintenance, standby); "
            "Medium_Load = normal production operations; "
            "Maximum_Load = peak production, all lines running. "
            "This feature is derived from the actual consumption level "
            "and directly influences energy usage patterns."
        )
    }
}


def load_data(filepath=None):
    """
    Load the Steel Industry Energy Consumption dataset from CSV.
    
    This function performs the following steps:
    1. Reads the CSV file from the raw data directory
    2. Parses the date column into proper datetime format
    3. Validates column names and data types
    4. Displays a comprehensive summary of the loaded data
    
    Parameters:
    -----------
    filepath : str, optional
        Full path to the CSV file. If None, uses the default
        path: data/raw/Steel_industry_data.csv
    
    Returns:
    --------
    pd.DataFrame
        The loaded dataset with parsed datetime column.
        
    Raises:
    -------
    FileNotFoundError
        If the CSV file doesn't exist at the specified path.
    """
    
    print_section_header("Data Loading")
    
    # --- Determine file path ---
    # If no path is provided, use the default location in data/raw/
    if filepath is None:
        filepath = os.path.join(RAW_DATA_DIR, "Steel_industry_data.csv")
    
    # --- Check if file exists ---
    # Provide a helpful error message if the dataset hasn't been downloaded
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"\n{'='*50}\n"
            f"  DATASET NOT FOUND\n"
            f"{'='*50}\n\n"
            f"  Expected file: {filepath}\n\n"
            f"  To fix this, either:\n"
            f"  1. Run: python src/generate_synthetic_data.py\n"
            f"  2. Download from Kaggle and place in data/raw/\n"
            f"     URL: https://www.kaggle.com/datasets/csafrit2/"
            f"steel-industry-energy-consumption\n"
        )
    
    print(f"  Loading data from: {filepath}")
    
    # --- Read the CSV file ---
    # parse_dates=False because the date format (DD/MM/YYYY) needs
    # custom parsing with dayfirst=True
    df = pd.read_csv(filepath)
    
    print(f"  Raw data loaded: {df.shape[0]:,} rows x {df.shape[1]} columns")
    
    # --- Parse the date column ---
    # The date column uses DD/MM/YYYY HH:MM format (European style)
    # dayfirst=True tells pandas to interpret 01/02/2018 as Feb 1st
    # (not Jan 2nd, which is the US default)
    df["date"] = pd.to_datetime(
        df["date"],          # Column to parse
        dayfirst=True,       # DD/MM/YYYY format (day comes first)
        format="mixed"       # Handle potential format variations
    )
    
    print(f"  Date column parsed: {df['date'].min()} to {df['date'].max()}")
    
    # --- Validate expected columns ---
    # Check that all expected columns exist in the loaded data
    expected_columns = list(FEATURE_DESCRIPTIONS.keys())
    missing_columns = [col for col in expected_columns if col not in df.columns]
    
    if missing_columns:
        print(f"\n  WARNING: Missing expected columns: {missing_columns}")
    else:
        print(f"  All {len(expected_columns)} expected columns found.")
    
    # --- Print comprehensive summary ---
    print_dataframe_summary(df, name="Steel Industry Energy Dataset")
    
    return df


def display_first_last_rows(df, n=5):
    """
    Display the first and last N rows of the DataFrame.
    
    This gives a quick visual inspection of the data,
    showing both the beginning and end of the dataset.
    
    Parameters:
    -----------
    df : pd.DataFrame
        The DataFrame to inspect
    n : int, default=5
        Number of rows to display from each end
    """
    
    print_section_header("Data Preview")
    
    # --- First N rows ---
    print(f"  FIRST {n} ROWS:")
    print(f"  {'─' * 100}")
    print(df.head(n).to_string(index=False))
    
    # --- Last N rows ---
    print(f"\n  LAST {n} ROWS:")
    print(f"  {'─' * 100}")
    print(df.tail(n).to_string(index=False))
    
    # --- Data types summary ---
    print(f"\n  COLUMN DATA TYPES:")
    print(f"  {'─' * 50}")
    for col in df.columns:
        print(f"    {col:<45} {str(df[col].dtype):<15}")


def display_feature_explanations():
    """
    Print detailed explanations of every feature in the dataset.
    
    This function iterates through the FEATURE_DESCRIPTIONS dictionary
    and prints a formatted, comprehensive description of each column,
    including its type, unit, and real-world significance.
    """
    
    print_section_header("Feature Explanations")
    
    for i, (feature_name, info) in enumerate(FEATURE_DESCRIPTIONS.items(), 1):
        # --- Feature header ---
        # Highlight the target variable
        target_marker = " <<< TARGET VARIABLE" if feature_name == TARGET_COLUMN else ""
        
        print(f"  [{i:02d}] {feature_name}{target_marker}")
        print(f"       Type: {info['type']} | Unit: {info['unit']}")
        print(f"       {info['description']}")
        print(f"       Detail: {info['detail']}")
        print()


def display_dataset_statistics(df):
    """
    Display comprehensive statistical summary of the dataset.
    
    Shows descriptive statistics for all numerical columns,
    value counts for categorical columns, and temporal range.
    
    Parameters:
    -----------
    df : pd.DataFrame
        The loaded dataset
    """
    
    print_section_header("Dataset Statistics")
    
    # --- Numerical features statistics ---
    print("  NUMERICAL FEATURES - Descriptive Statistics:")
    print(f"  {'─' * 100}")
    
    # Select only numerical columns for statistics
    numerical_df = df.select_dtypes(include=[np.number])
    
    # Display standard statistics: count, mean, std, min, 25%, 50%, 75%, max
    print(numerical_df.describe().round(4).to_string())
    
    # --- Categorical features value counts ---
    print(f"\n  CATEGORICAL FEATURES - Value Distributions:")
    print(f"  {'─' * 60}")
    
    for col in CATEGORICAL_COLUMNS:
        if col in df.columns:
            print(f"\n  {col}:")
            # Get value counts and calculate percentages
            counts = df[col].value_counts()
            total = len(df)
            for value, count in counts.items():
                pct = (count / total) * 100
                bar = "#" * int(pct / 2)  # Simple visual bar
                print(f"    {value:<20} {count:>6,} ({pct:>5.1f}%) {bar}")
    
    # --- Temporal range ---
    if "date" in df.columns:
        print(f"\n  TEMPORAL RANGE:")
        print(f"  {'─' * 40}")
        print(f"    Start Date : {df['date'].min()}")
        print(f"    End Date   : {df['date'].max()}")
        
        # Calculate the time span
        time_span = df['date'].max() - df['date'].min()
        print(f"    Duration   : {time_span.days} days")
        print(f"    Records    : {len(df):,}")
        
        # Calculate average records per day
        avg_per_day = len(df) / max(time_span.days, 1)
        print(f"    Avg/Day    : {avg_per_day:.1f} records")


# ============================================================
# MAIN EXECUTION
# ============================================================
# When run directly, loads the dataset and displays all information

if __name__ == "__main__":
    
    # Step 1: Ensure project directories exist
    ensure_directories_exist()
    
    # Step 2: Load the dataset
    df = load_data()
    
    # Step 3: Display first and last rows
    display_first_last_rows(df)
    
    # Step 4: Display detailed feature explanations
    display_feature_explanations()
    
    # Step 5: Display comprehensive statistics
    display_dataset_statistics(df)
    
    # Step 6: Final summary
    print_section_header("Data Loading Complete")
    print(f"  Dataset is ready for preprocessing!")
    print(f"  Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"  Target: {TARGET_COLUMN}")
    print(f"  Next Step: Run data_preprocessing.py")
