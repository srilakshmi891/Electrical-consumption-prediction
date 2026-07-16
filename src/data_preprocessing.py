# ============================================================
# data_preprocessing.py — Data Cleaning & Preprocessing Pipeline
# ============================================================
# PURPOSE:
# Clean and preprocess the raw Steel Industry Energy Consumption
# dataset through a systematic pipeline:
#   1. Handle missing values (median imputation for numerical,
#      mode imputation for categorical)
#   2. Remove duplicate records
#   3. Detect and treat outliers (IQR method + Z-score analysis)
#   4. Encode categorical variables (Label + One-Hot Encoding)
#   5. Scale numerical features (StandardScaler)
#   6. Save the processed dataset
#
# USAGE:
#   python src/data_preprocessing.py
#
# OUTPUT:
#   data/processed/processed_data.csv
#   data/processed/preprocessing_report.txt
# ============================================================

# --- Standard Library Imports ---
import os      # File path operations
import sys     # System path manipulation

# --- Third-Party Imports ---
import numpy as np                          # Numerical computing
import pandas as pd                         # Data manipulation
from sklearn.preprocessing import (
    LabelEncoder,                           # Convert categories to integers
    StandardScaler                          # Standardize features (mean=0, std=1)
)

# --- Add project root to Python path ---
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --- Local Imports ---
from src.utils import (
    RAW_DATA_DIR,              # Path to data/raw/
    PROCESSED_DATA_DIR,        # Path to data/processed/
    TARGET_COLUMN,             # "Usage_kWh"
    CATEGORICAL_COLUMNS,       # ["WeekStatus", "Day_of_week", "Load_Type"]
    NUMERICAL_COLUMNS,         # List of numerical feature names
    RANDOM_STATE,              # 42 — reproducibility seed
    print_section_header,      # Formatted console headers
    print_dataframe_summary,   # Quick DataFrame inspection
    save_dataframe,            # Save CSV with confirmation
    ensure_directories_exist   # Create project folders
)
from src.data_loader import load_data      # Load raw dataset


# ============================================================
# STEP 1: HANDLE MISSING VALUES
# ============================================================

def handle_missing_values(df):
    """
    Detect and impute missing values in the dataset.
    
    Strategy:
    - Numerical columns: Median imputation
      (Median is preferred over mean because it is robust to outliers.
       In skewed distributions, mean can be pulled by extreme values,
       while median represents the true center of the data.)
    - Categorical columns: Mode imputation
      (Mode = most frequent value. Since categories have limited
       options, the most common value is the safest imputation.)
    - Date column: Forward fill
      (Missing timestamps are filled with the previous valid value,
       which maintains temporal continuity.)
    
    Parameters:
    -----------
    df : pd.DataFrame
        The raw dataset with potential missing values
    
    Returns:
    --------
    pd.DataFrame
        Dataset with all missing values handled
    """
    
    print_section_header("Step 1: Handling Missing Values")
    
    # --- Report missing values BEFORE imputation ---
    # Calculate total and percentage of missing values per column
    missing_before = df.isnull().sum()
    missing_pct = (missing_before / len(df)) * 100
    total_missing = missing_before.sum()
    
    print(f"  Total missing values: {total_missing:,}")
    print(f"  Affected columns: {(missing_before > 0).sum()}\n")
    
    # Display column-by-column missing value report
    print(f"  {'Column':<45} {'Missing':>8} {'Percent':>8}")
    print(f"  {'─' * 65}")
    
    for col in df.columns:
        if missing_before[col] > 0:
            print(f"  {col:<45} {missing_before[col]:>8,} {missing_pct[col]:>7.2f}%")
    
    # --- Make a copy to avoid modifying the original ---
    # .copy() creates a deep copy, preventing SettingWithCopyWarning
    df_clean = df.copy()
    
    # --- Impute numerical columns with MEDIAN ---
    # Median imputation formula: X_imputed = median(X_non_missing)
    # Why median over mean?
    #   - Mean of [1, 2, 3, 4, 100] = 22.0 (skewed by outlier)
    #   - Median of [1, 2, 3, 4, 100] = 3.0 (robust to outlier)
    
    numerical_cols_with_target = NUMERICAL_COLUMNS + [TARGET_COLUMN]
    
    for col in numerical_cols_with_target:
        if col in df_clean.columns and df_clean[col].isnull().sum() > 0:
            # Calculate median of non-missing values
            median_value = df_clean[col].median()
            
            # Count how many values will be imputed
            n_imputed = df_clean[col].isnull().sum()
            
            # Fill missing values with the median
            df_clean[col] = df_clean[col].fillna(median_value)
            
            print(f"\n  IMPUTED: {col}")
            print(f"    Strategy: Median = {median_value:.4f}")
            print(f"    Values filled: {n_imputed:,}")
    
    # --- Impute categorical columns with MODE ---
    # Mode = most frequently occurring value
    # Example: If WeekStatus has 70% "Weekday" and 30% "Weekend",
    #          missing values are filled with "Weekday"
    
    for col in CATEGORICAL_COLUMNS:
        if col in df_clean.columns and df_clean[col].isnull().sum() > 0:
            # mode()[0] gets the most frequent value
            # (mode() returns a Series; [0] gets the first/most common)
            mode_value = df_clean[col].mode()[0]
            
            n_imputed = df_clean[col].isnull().sum()
            
            df_clean[col] = df_clean[col].fillna(mode_value)
            
            print(f"\n  IMPUTED: {col}")
            print(f"    Strategy: Mode = '{mode_value}'")
            print(f"    Values filled: {n_imputed:,}")
    
    # --- Handle missing dates with forward fill ---
    # Forward fill (ffill) propagates the last valid observation forward
    # This is appropriate for time-series data where gaps should be
    # filled with the nearest previous timestamp
    if "date" in df_clean.columns and df_clean["date"].isnull().sum() > 0:
        df_clean["date"] = df_clean["date"].ffill()
        print(f"\n  IMPUTED: date (forward fill)")
    
    # --- Verify no missing values remain ---
    remaining_missing = df_clean.isnull().sum().sum()
    print(f"\n  RESULT: Missing values remaining = {remaining_missing}")
    
    if remaining_missing == 0:
        print("  [SUCCESS] All missing values have been handled!")
    else:
        print(f"  [WARNING] {remaining_missing} missing values still remain!")
    
    return df_clean


# ============================================================
# STEP 2: REMOVE DUPLICATES
# ============================================================

def remove_duplicates(df):
    """
    Identify and remove duplicate rows from the dataset.
    
    Duplicates can arise from:
    - Sensor re-transmissions (same reading sent twice)
    - Data pipeline errors (ETL job ran twice)
    - Merge/join artifacts (same record matched multiple times)
    
    We remove ALL duplicate occurrences except the first one,
    preserving the original record.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset potentially containing duplicate rows
    
    Returns:
    --------
    pd.DataFrame
        Dataset with duplicates removed
    """
    
    print_section_header("Step 2: Removing Duplicates")
    
    # --- Count duplicates BEFORE removal ---
    # duplicated() returns True for rows that are exact copies
    # of a previously seen row (all columns must match)
    n_duplicates = df.duplicated().sum()
    total_rows = len(df)
    pct_duplicates = (n_duplicates / total_rows) * 100
    
    print(f"  Total rows: {total_rows:,}")
    print(f"  Duplicate rows found: {n_duplicates:,} ({pct_duplicates:.2f}%)")
    
    if n_duplicates > 0:
        # --- Remove duplicates ---
        # keep='first' preserves the first occurrence and removes
        # all subsequent duplicates. This is the standard approach.
        df_deduped = df.drop_duplicates(keep="first").reset_index(drop=True)
        
        # reset_index(drop=True) re-numbers the index from 0 after
        # rows are removed, preventing gaps in the index
        
        rows_removed = total_rows - len(df_deduped)
        print(f"  Rows removed: {rows_removed:,}")
        print(f"  Rows remaining: {len(df_deduped):,}")
        print("  [SUCCESS] Duplicates removed!")
        
        return df_deduped
    else:
        print("  [INFO] No duplicates found. Dataset is clean.")
        return df


# ============================================================
# STEP 3: DETECT AND TREAT OUTLIERS
# ============================================================

def detect_outliers_iqr(df, column):
    """
    Detect outliers using the Interquartile Range (IQR) method.
    
    The IQR method is a robust statistical technique:
    - Q1 = 25th percentile (first quartile)
    - Q3 = 75th percentile (third quartile)
    - IQR = Q3 - Q1 (spread of middle 50% of data)
    - Lower bound = Q1 - 1.5 * IQR
    - Upper bound = Q3 + 1.5 * IQR
    
    Any value below the lower bound or above the upper bound
    is classified as an outlier. The 1.5 multiplier is a standard
    statistical convention (proposed by John Tukey in 1977).
    
    Parameters:
    -----------
    df : pd.DataFrame
        The dataset
    column : str
        Name of the column to check for outliers
    
    Returns:
    --------
    tuple : (lower_bound, upper_bound, n_outliers, outlier_pct)
    """
    
    # Calculate Q1 (25th percentile) and Q3 (75th percentile)
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    
    # IQR = distance between Q3 and Q1
    IQR = Q3 - Q1
    
    # Define outlier boundaries using 1.5 * IQR rule
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # Count outliers (values outside the bounds)
    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    n_outliers = len(outliers)
    outlier_pct = (n_outliers / len(df)) * 100
    
    return lower_bound, upper_bound, n_outliers, outlier_pct


def detect_outliers_zscore(df, column, threshold=3):
    """
    Detect outliers using the Z-Score method.
    
    The Z-score measures how many standard deviations a value
    is from the mean:
    
        Z = (X - mean) / std
    
    Convention:
    - |Z| < 1: Within 1 std (68.2% of data) — normal
    - |Z| < 2: Within 2 std (95.4% of data) — normal
    - |Z| < 3: Within 3 std (99.7% of data) — normal
    - |Z| >= 3: Beyond 3 std (0.3% of data) — OUTLIER
    
    Parameters:
    -----------
    df : pd.DataFrame
        The dataset
    column : str
        Column to analyze
    threshold : float, default=3
        Z-score threshold for outlier classification
    
    Returns:
    --------
    tuple : (n_outliers, outlier_pct)
    """
    
    # Calculate Z-scores for the column
    mean = df[column].mean()
    std = df[column].std()
    
    # Avoid division by zero if std is 0
    if std == 0:
        return 0, 0.0
    
    # Calculate absolute Z-scores
    z_scores = np.abs((df[column] - mean) / std)
    
    # Count values exceeding the threshold
    n_outliers = (z_scores > threshold).sum()
    outlier_pct = (n_outliers / len(df)) * 100
    
    return n_outliers, outlier_pct


def treat_outliers(df):
    """
    Detect outliers using both IQR and Z-Score methods, then
    treat them using the capping/clipping approach.
    
    Treatment strategy: CAPPING (Winsorization)
    - Values below the lower bound are set to the lower bound
    - Values above the upper bound are set to the upper bound
    
    Why capping instead of removal?
    - Preserves sample size (important for model training)
    - Maintains the relative ordering of values
    - Avoids introducing bias from selective deletion
    - In industrial data, extreme values may be genuine (peak loads)
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset with potential outliers
    
    Returns:
    --------
    pd.DataFrame
        Dataset with outliers capped to IQR bounds
    """
    
    print_section_header("Step 3: Outlier Detection & Treatment")
    
    # Columns to check for outliers (numerical features + target)
    columns_to_check = NUMERICAL_COLUMNS + [TARGET_COLUMN]
    
    # Filter to only columns present in the DataFrame
    columns_to_check = [col for col in columns_to_check if col in df.columns]
    
    df_treated = df.copy()
    
    # --- Display outlier analysis report ---
    print(f"  {'Column':<45} {'IQR Outliers':>14} {'Z-Score Outliers':>18}")
    print(f"  {'─' * 80}")
    
    total_capped = 0  # Track total values modified
    
    for col in columns_to_check:
        # Skip if column has no valid data
        if df_treated[col].isnull().all():
            continue
        
        # --- IQR Method Analysis ---
        lower, upper, n_iqr, pct_iqr = detect_outliers_iqr(df_treated, col)
        
        # --- Z-Score Method Analysis ---
        n_zscore, pct_zscore = detect_outliers_zscore(df_treated, col)
        
        # Display results for this column
        print(f"  {col:<45} {n_iqr:>6} ({pct_iqr:>5.2f}%)   {n_zscore:>6} ({pct_zscore:>5.2f}%)")
        
        # --- Apply capping using IQR bounds ---
        # np.clip limits values to [lower_bound, upper_bound]
        # Values below lower are set to lower; above upper set to upper
        if n_iqr > 0:
            df_treated[col] = np.clip(df_treated[col], lower, upper)
            total_capped += n_iqr
    
    print(f"\n  TREATMENT: Capping (Winsorization) using IQR bounds")
    print(f"  Total values capped: {total_capped:,}")
    print("  [SUCCESS] Outliers treated!")
    
    return df_treated


# ============================================================
# STEP 4: ENCODE CATEGORICAL VARIABLES
# ============================================================

def encode_categorical_variables(df):
    """
    Convert categorical (text) variables to numerical format
    for machine learning model compatibility.
    
    Two encoding strategies are used:
    
    1. LABEL ENCODING (for ordinal/binary categories):
       - WeekStatus: Weekday=1, Weekend=0
       - Converts text to integers, preserving order if applicable
       - Used when the category has a natural ordering or is binary
    
    2. ONE-HOT ENCODING (for nominal categories):
       - Day_of_week: Creates 7 binary columns (Mon=1/0, Tue=1/0, ...)
       - Load_Type: Creates 3 binary columns (Light=1/0, Medium=1/0, Max=1/0)
       - Used when categories have no natural ordering
       - Prevents the model from assuming numerical relationships
         (e.g., Monday=0, Tuesday=1 doesn't mean Tuesday > Monday)
    
    drop_first=True is used for One-Hot Encoding to avoid the
    "dummy variable trap" (multicollinearity). If you have N categories,
    you only need N-1 binary columns (the Nth is implied).
    Example: If Monday and Tuesday are both 0, it must be another day.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset with categorical columns
    
    Returns:
    --------
    pd.DataFrame
        Dataset with all categories converted to numbers
    dict
        Dictionary of LabelEncoders for inverse transformation
    """
    
    print_section_header("Step 4: Encoding Categorical Variables")
    
    df_encoded = df.copy()
    
    # Dictionary to store encoders (needed for inverse transform later)
    # We save these so the Streamlit app can decode predictions
    label_encoders = {}
    
    # --- LABEL ENCODING for binary/ordinal variables ---
    # WeekStatus has only 2 values (Weekday/Weekend), so Label Encoding
    # is efficient and doesn't increase dimensionality
    
    label_encode_cols = ["WeekStatus"]
    
    for col in label_encode_cols:
        if col in df_encoded.columns:
            # Create a new LabelEncoder instance for this column
            le = LabelEncoder()
            
            # fit_transform() learns the mapping AND applies it
            # e.g., ['Weekday', 'Weekend', 'Weekday'] -> [1, 0, 1]
            df_encoded[col] = le.fit_transform(df_encoded[col])
            
            # Store the encoder for later use
            label_encoders[col] = le
            
            # Display the encoding mapping
            mapping = dict(zip(le.classes_, le.transform(le.classes_)))
            print(f"  LABEL ENCODED: {col}")
            print(f"    Mapping: {mapping}")
    
    # --- ONE-HOT ENCODING for nominal variables ---
    # Day_of_week (7 categories) and Load_Type (3 categories)
    # One-Hot creates binary indicator columns for each category
    
    onehot_encode_cols = ["Day_of_week", "Load_Type", "Time_of_Day"]
    
    # Filter to columns that exist in the DataFrame
    onehot_encode_cols = [col for col in onehot_encode_cols 
                          if col in df_encoded.columns]
    
    if onehot_encode_cols:
        print(f"\n  ONE-HOT ENCODING: {onehot_encode_cols}")
        
        # pd.get_dummies() creates binary columns
        # drop_first=True removes one category per feature to avoid
        # multicollinearity (the "dummy variable trap")
        # prefix keeps column names clear (e.g., "Day_of_week_Tuesday")
        df_encoded = pd.get_dummies(
            df_encoded,
            columns=onehot_encode_cols,    # Columns to encode
            drop_first=True,                # Drop first category
            dtype=int                       # Use 0/1 integers instead of True/False
        )
        
        # Report the new columns created
        new_cols = [col for col in df_encoded.columns 
                    if any(col.startswith(prefix) for prefix in onehot_encode_cols)]
        print(f"    New columns created: {len(new_cols)}")
        for col in new_cols:
            print(f"      - {col}")
    
    # Display final column count
    print(f"\n  Columns before encoding: {len(df.columns)}")
    print(f"  Columns after encoding:  {len(df_encoded.columns)}")
    print("  [SUCCESS] Categorical encoding complete!")
    
    return df_encoded, label_encoders


# ============================================================
# STEP 5: SCALE NUMERICAL FEATURES
# ============================================================

def scale_numerical_features(df):
    """
    Standardize numerical features using StandardScaler.
    
    StandardScaler transforms features so that they have:
    - Mean (mu) = 0
    - Standard Deviation (sigma) = 1
    
    Formula: X_scaled = (X - mean) / std
    
    WHY SCALING IS IMPORTANT:
    1. Distance-based algorithms (KNN, SVM) are sensitive to feature
       magnitude. A feature in range [0, 86400] would dominate a
       feature in range [0, 1] without scaling.
    
    2. Gradient descent converges faster when features are on the
       same scale (relevant for Linear/Ridge/Lasso Regression).
    
    3. Regularized models (Ridge, Lasso) penalize coefficients based
       on magnitude. Without scaling, features with larger values
       receive disproportionally large penalties.
    
    NOTE: Tree-based models (Decision Tree, Random Forest, XGBoost)
    are NOT sensitive to feature scaling because they split on 
    thresholds, not distances. However, we scale all features for
    consistency and fair comparison across all 7 models.
    
    IMPORTANT: We do NOT scale the target variable (Usage_kWh).
    Scaling the target would require inverse-transforming all
    predictions, adding complexity without benefit.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset with encoded categorical variables
    
    Returns:
    --------
    pd.DataFrame
        Dataset with scaled numerical features
    StandardScaler
        Fitted scaler object (needed for transforming new data
        in the Streamlit app)
    """
    
    print_section_header("Step 5: Scaling Numerical Features")
    
    df_scaled = df.copy()
    
    # --- Identify columns to scale ---
    # Scale all numerical columns EXCEPT the target and date
    # We find numerical columns dynamically to include any
    # new features created during encoding
    exclude_cols = [TARGET_COLUMN, "date"]
    
    # Select numerical columns (int64, float64) excluding target and date
    scale_cols = [
        col for col in df_scaled.select_dtypes(include=[np.number]).columns
        if col not in exclude_cols
    ]
    
    print(f"  Columns to scale: {len(scale_cols)}")
    print(f"  Excluded from scaling: {exclude_cols}")
    
    # --- Display BEFORE scaling statistics ---
    print(f"\n  BEFORE Scaling (sample statistics):")
    print(f"  {'Column':<45} {'Mean':>12} {'Std':>12} {'Min':>12} {'Max':>12}")
    print(f"  {'─' * 95}")
    
    # Show stats for first 5 columns to keep output manageable
    for col in scale_cols[:5]:
        print(f"  {col:<45} {df_scaled[col].mean():>12.4f} {df_scaled[col].std():>12.4f} "
              f"{df_scaled[col].min():>12.4f} {df_scaled[col].max():>12.4f}")
    
    if len(scale_cols) > 5:
        print(f"  ... and {len(scale_cols) - 5} more columns")
    
    # --- Apply StandardScaler ---
    # Create scaler instance
    scaler = StandardScaler()
    
    # fit_transform() does two things:
    # 1. fit(): Calculates mean and std for each column
    # 2. transform(): Applies the formula (X - mean) / std
    df_scaled[scale_cols] = scaler.fit_transform(df_scaled[scale_cols])
    
    # --- Display AFTER scaling statistics ---
    print(f"\n  AFTER Scaling (should show mean~0, std~1):")
    print(f"  {'Column':<45} {'Mean':>12} {'Std':>12} {'Min':>12} {'Max':>12}")
    print(f"  {'─' * 95}")
    
    for col in scale_cols[:5]:
        print(f"  {col:<45} {df_scaled[col].mean():>12.4f} {df_scaled[col].std():>12.4f} "
              f"{df_scaled[col].min():>12.4f} {df_scaled[col].max():>12.4f}")
    
    if len(scale_cols) > 5:
        print(f"  ... and {len(scale_cols) - 5} more columns")
    
    print(f"\n  Scaler type: StandardScaler (mean=0, std=1)")
    print("  [SUCCESS] Numerical features scaled!")
    
    return df_scaled, scaler


# ============================================================
# STEP 6: GENERATE PREPROCESSING REPORT
# ============================================================

def generate_preprocessing_report(df_original, df_processed, report_path):
    """
    Generate a comprehensive text report summarizing all
    preprocessing steps applied to the dataset.
    
    This report serves as documentation for:
    - Auditing the data pipeline
    - Reproducing the preprocessing steps
    - Interview discussion points
    - Project documentation
    
    Parameters:
    -----------
    df_original : pd.DataFrame
        The raw dataset before preprocessing
    df_processed : pd.DataFrame
        The cleaned dataset after preprocessing
    report_path : str
        File path to save the report
    """
    
    report_lines = [
        "=" * 60,
        "  PREPROCESSING REPORT",
        "  Electricity Consumption Prediction Project",
        "=" * 60,
        "",
        f"  Date Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "  DATASET TRANSFORMATION SUMMARY:",
        f"  {'─' * 50}",
        f"  Original shape:   {df_original.shape[0]:,} rows x {df_original.shape[1]} cols",
        f"  Processed shape:  {df_processed.shape[0]:,} rows x {df_processed.shape[1]} cols",
        f"  Rows removed:     {df_original.shape[0] - df_processed.shape[0]:,}",
        f"  Columns added:    {df_processed.shape[1] - df_original.shape[1]}",
        "",
        "  STEPS APPLIED:",
        "  1. Missing Value Imputation (Median for numerical, Mode for categorical)",
        "  2. Duplicate Removal (keep='first')",
        "  3. Outlier Treatment (IQR capping/Winsorization)",
        "  4. Categorical Encoding (Label + One-Hot)",
        "  5. Numerical Scaling (StandardScaler)",
        "",
        "  PROCESSED COLUMNS:",
        f"  {'─' * 50}",
    ]
    
    # List all columns in the processed dataset
    for i, col in enumerate(df_processed.columns, 1):
        dtype = str(df_processed[col].dtype)
        report_lines.append(f"  {i:>3}. {col:<45} ({dtype})")
    
    report_lines.extend([
        "",
        "  PROCESSED DATA STATISTICS:",
        f"  {'─' * 50}",
        df_processed.describe().round(4).to_string(),
        "",
        "=" * 60,
        "  END OF REPORT",
        "=" * 60
    ])
    
    # Write report to file
    report_text = "\n".join(report_lines)
    
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    
    print(f"\n  Preprocessing report saved: {report_path}")


# ============================================================
# MAIN PREPROCESSING PIPELINE
# ============================================================

def run_preprocessing_pipeline():
    """
    Execute the complete data preprocessing pipeline.
    
    This function orchestrates all preprocessing steps in the
    correct order and saves the results:
    
    1. Load raw data
    2. Handle missing values (median/mode imputation)
    3. Remove duplicates
    4. Detect and treat outliers (IQR capping)
    5. Encode categorical variables
    6. Scale numerical features
    7. Save processed data and report
    
    Returns:
    --------
    pd.DataFrame
        The fully preprocessed dataset
    StandardScaler
        Fitted scaler for use in prediction
    dict
        Label encoders for categorical decoding
    """
    
    print_section_header("Data Preprocessing Pipeline")
    print("  Starting comprehensive data cleaning pipeline...\n")
    
    # --- Ensure output directories exist ---
    ensure_directories_exist()
    
    # --- Load the raw dataset ---
    df_original = load_data()
    
    # Save a reference to the original for the report
    df_report_original = df_original.copy()
    
    # ─────────────────────────────────────────────────
    # STEP 1: Handle Missing Values
    # ─────────────────────────────────────────────────
    df = handle_missing_values(df_original)
    
    # ─────────────────────────────────────────────────
    # STEP 2: Remove Duplicates
    # ─────────────────────────────────────────────────
    df = remove_duplicates(df)
    
    # ─────────────────────────────────────────────────
    # STEP 3: Detect and Treat Outliers
    # ─────────────────────────────────────────────────
    df = treat_outliers(df)
    
    # ─────────────────────────────────────────────────
    # STEP 4: Encode Categorical Variables
    # ─────────────────────────────────────────────────
    df, label_encoders = encode_categorical_variables(df)
    
    # ─────────────────────────────────────────────────
    # STEP 5: Scale Numerical Features
    # ─────────────────────────────────────────────────
    df, scaler = scale_numerical_features(df)
    
    # ─────────────────────────────────────────────────
    # STEP 6: Save Processed Data
    # ─────────────────────────────────────────────────
    print_section_header("Step 6: Saving Processed Data")
    
    # Save the fully processed dataset to CSV
    output_path = os.path.join(PROCESSED_DATA_DIR, "processed_data.csv")
    save_dataframe(df, output_path, description="Processed Dataset")
    
    # Generate and save the preprocessing report
    report_path = os.path.join(PROCESSED_DATA_DIR, "preprocessing_report.txt")
    generate_preprocessing_report(df_report_original, df, report_path)
    
    # --- Save the scaler for use in Streamlit app ---
    # The scaler is saved separately because it needs to be loaded
    # when making predictions on new data (to apply the same
    # transformation used during training)
    import joblib
    scaler_path = os.path.join(PROCESSED_DATA_DIR, "scaler.joblib")
    joblib.dump(scaler, scaler_path)
    print(f"  Scaler saved: {scaler_path}")
    
    # Save label encoders for the Streamlit app
    encoders_path = os.path.join(PROCESSED_DATA_DIR, "label_encoders.joblib")
    joblib.dump(label_encoders, encoders_path)
    print(f"  Label encoders saved: {encoders_path}")
    
    # ─────────────────────────────────────────────────
    # FINAL SUMMARY
    # ─────────────────────────────────────────────────
    print_section_header("Preprocessing Pipeline Complete")
    
    print(f"  BEFORE: {df_report_original.shape[0]:,} rows x {df_report_original.shape[1]} columns")
    print(f"  AFTER:  {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"\n  Rows removed (duplicates): {df_report_original.shape[0] - df.shape[0]:,}")
    print(f"  Columns added (encoding):  {df.shape[1] - df_report_original.shape[1]}")
    print(f"\n  Output files:")
    print(f"    - {output_path}")
    print(f"    - {report_path}")
    print(f"    - {scaler_path}")
    print(f"    - {encoders_path}")
    print(f"\n  Next Step: Run feature_engineering.py")
    
    # Display final DataFrame summary
    print_dataframe_summary(df, name="Processed Dataset")
    
    return df, scaler, label_encoders


# ============================================================
# MAIN EXECUTION
# ============================================================
# When run directly, execute the full preprocessing pipeline

if __name__ == "__main__":
    
    # Execute the complete pipeline
    df_processed, scaler, encoders = run_preprocessing_pipeline()
    
    # Display a preview of the processed data
    print("\n  First 5 rows of processed data:")
    print(df_processed.head().to_string())
