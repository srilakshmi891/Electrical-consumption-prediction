# ============================================================
# utils.py — Shared Utility Functions & Constants
# ============================================================
# This module contains helper functions and constants used
# across the entire project for consistency and DRY principles.
# ============================================================

# --- Standard Library Imports ---
import os          # For file path operations
import warnings    # To suppress unnecessary warnings during execution

# --- Third-Party Imports ---
import numpy as np    # Numerical computing
import pandas as pd   # Data manipulation

# ============================================================
# PROJECT PATHS — Centralized path management
# ============================================================
# Using os.path ensures cross-platform compatibility (Windows/Linux/Mac)

# Root directory of the project (two levels up from src/utils.py)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data directories
DATA_DIR = os.path.join(PROJECT_ROOT, "data")                    # Base data directory
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")                     # Original, untouched data
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")         # Cleaned & engineered data
PREDICTIONS_DIR = os.path.join(DATA_DIR, "predictions")          # Model prediction outputs

# Model directory
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")                # Saved ML models

# Reports directory
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")              # Analysis reports
FIGURES_DIR = os.path.join(REPORTS_DIR, "figures")               # EDA visualization plots

# Dashboard directory
DASHBOARD_DIR = os.path.join(PROJECT_ROOT, "dashboard")          # Power BI exports

# ============================================================
# CONSTANTS — Shared across modules
# ============================================================

# Target variable name (what we are predicting)
TARGET_COLUMN = "Usage_kWh"

# Categorical feature columns in the dataset
CATEGORICAL_COLUMNS = ["WeekStatus", "Day_of_week", "Load_Type"]

# Numerical feature columns in the dataset (excluding target)
NUMERICAL_COLUMNS = [
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "CO2(tCO2)",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
    "NSM"
]

# Random seed for reproducibility across all experiments
RANDOM_STATE = 42

# Train-test split ratio (80% train, 20% test)
TEST_SIZE = 0.20


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def ensure_directories_exist():
    """
    Create all required project directories if they don't exist.
    
    This function is called at the start of the pipeline to ensure
    the folder structure is in place before any data is written.
    """
    # List of all directories that need to exist
    directories = [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        PREDICTIONS_DIR,
        MODELS_DIR,
        FIGURES_DIR,
        DASHBOARD_DIR
    ]
    
    # Create each directory (including parent dirs) if it doesn't exist
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        
    print("✅ All project directories verified/created successfully.")


def suppress_warnings():
    """
    Suppress common warnings that clutter output during development.
    
    Warnings suppressed:
    - FutureWarning: Deprecation notices from libraries
    - UserWarning: Non-critical user warnings from sklearn/xgboost
    """
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    print("✅ Warnings suppressed for clean output.")


def print_section_header(title):
    """
    Print a formatted section header for clear console output.
    
    Parameters:
    -----------
    title : str
        The title text to display in the header
    
    Example Output:
    ════════════════════════════════════════
      DATA PREPROCESSING
    ════════════════════════════════════════
    """
    width = 50  # Total width of the header line
    print("\n" + "═" * width)
    print(f"  {title.upper()}")
    print("═" * width + "\n")


def print_dataframe_summary(df, name="DataFrame"):
    """
    Print a comprehensive summary of a DataFrame for quick inspection.
    
    Parameters:
    -----------
    df : pd.DataFrame
        The DataFrame to summarize
    name : str
        A descriptive name for the DataFrame
        
    Displays:
    - Shape (rows × columns)
    - Column data types
    - Missing value counts
    - Basic statistics
    """
    print(f"\n📊 {name} Summary:")
    print(f"   Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"   Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    print(f"\n   Column Types:")
    
    # Count columns by data type
    for dtype, count in df.dtypes.value_counts().items():
        print(f"     - {dtype}: {count} columns")
    
    # Report missing values
    missing = df.isnull().sum()
    missing_cols = missing[missing > 0]
    
    if len(missing_cols) > 0:
        print(f"\n   ⚠️  Missing Values Found:")
        for col, count in missing_cols.items():
            pct = (count / len(df)) * 100
            print(f"     - {col}: {count:,} ({pct:.2f}%)")
    else:
        print(f"\n   ✅ No missing values detected.")
    
    print()


def save_dataframe(df, filepath, description="data"):
    """
    Save a DataFrame to CSV with confirmation message.
    
    Parameters:
    -----------
    df : pd.DataFrame
        The DataFrame to save
    filepath : str
        Full path where the CSV will be saved
    description : str
        Human-readable description for the confirmation message
    """
    # Ensure the parent directory exists
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Save to CSV without the DataFrame index
    df.to_csv(filepath, index=False)
    
    # Confirm save with file size info
    file_size_mb = os.path.getsize(filepath) / 1024**2
    print(f"💾 Saved {description}: {filepath}")
    print(f"   File size: {file_size_mb:.2f} MB | Rows: {df.shape[0]:,}")


# ============================================================
# MODULE INITIALIZATION
# ============================================================
# When this module is imported, automatically set up directories
# This ensures the project structure is always ready

if __name__ == "__main__":
    # If run directly, create all directories and display paths
    print_section_header("Project Utility Configuration")
    ensure_directories_exist()
    print(f"\n📁 Project Root: {PROJECT_ROOT}")
    print(f"📁 Raw Data:     {RAW_DATA_DIR}")
    print(f"📁 Processed:    {PROCESSED_DATA_DIR}")
    print(f"📁 Models:       {MODELS_DIR}")
    print(f"📁 Figures:      {FIGURES_DIR}")
    print(f"📁 Dashboard:    {DASHBOARD_DIR}")
