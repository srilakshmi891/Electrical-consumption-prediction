# ============================================================
# model_training.py — Model Training & Comparison Pipeline
# ============================================================
# PURPOSE:
# Loads the processed feature-engineered dataset, splits it into
# train and test sets, and trains 7 different regression models:
#   1. Linear Regression
#   2. Ridge Regression
#   3. Lasso Regression
#   4. Decision Tree Regressor
#   5. Random Forest Regressor
#   6. Gradient Boosting Regressor
#   7. XGBoost Regressor
#
# It saves all trained models to the models/ folder and outputs
# a comparison of their performance metrics (MAE, MSE, RMSE, R2)
# to help select the best candidate.
#
# USAGE:
#   python src/model_training.py
# ============================================================

# --- Standard Library Imports ---
import os
import sys
import time

# --- Third-Party Imports ---
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --- Add project root to Python path ---
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --- Local Imports ---
from src.utils import (
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    TARGET_COLUMN,
    RANDOM_STATE,
    TEST_SIZE,
    print_section_header,
    ensure_directories_exist
)

def load_processed_data():
    """Load the preprocessed and feature-engineered dataset."""
    filepath = os.path.join(PROCESSED_DATA_DIR, "processed_data.csv")
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Processed data file not found at {filepath}. "
            "Please run src/feature_engineering.py first."
        )
    df = pd.read_csv(filepath)
    print(f"✅ Processed dataset loaded successfully from: {filepath}")
    print(f"   Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df

def prepare_train_test_split(df):
    """
    Split the dataset into training and testing features/target.
    
    Drops non-predictive columns like 'date' and splits features (X)
    and target variable (y).
    """
    # Drop date column and the target column to isolate predictive features
    features_to_drop = [TARGET_COLUMN, "date"]
    
    # Also drop 'Time_of_Day' column if it was saved as a raw categorical object column
    # since we one-hot encoded it into separate columns
    if "Time_of_Day" in df.columns:
        features_to_drop.append("Time_of_Day")
        
    X = df.drop(columns=features_to_drop)
    y = df[TARGET_COLUMN]
    
    # Perform 80/20 train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )
    
    print(f"\n📊 Data Partitioning:")
    print(f"   - Training Features Set (X_train) Shape : {X_train.shape[0]:,} rows x {X_train.shape[1]} cols")
    print(f"   - Testing Features Set (X_test) Shape   : {X_test.shape[0]:,} rows x {X_test.shape[1]} cols")
    
    return X_train, X_test, y_train, y_test

def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """
    Train and evaluate all 7 models.
    
    Returns a comparison DataFrame containing the metrics for each model.
    """
    # Define the dictionary of models with default hyperparameters
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Lasso Regression": Lasso(alpha=0.1, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=RANDOM_STATE),
        "XGBoost": XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=RANDOM_STATE, n_jobs=-1)
    }
    
    comparison_results = []
    
    print_section_header("Step 6: Training Regression Models")
    
    for name, model in models.items():
        print(f"🚀 Training {name}...")
        
        # Measure training duration
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate evaluation metrics
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        # Save results
        comparison_results.append({
            "Model": name,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2 Score": r2,
            "Training Time (s)": training_time
        })
        
        # Save model file
        model_filename = f"{name.lower().replace(' ', '_')}.joblib"
        model_path = os.path.join(MODELS_DIR, model_filename)
        joblib.dump(model, model_path)
        
        print(f"   - Finished in {training_time:.3f} seconds")
        print(f"   - R2 Score: {r2:.4f} | RMSE: {rmse:.4f}")
        
    # Convert results list to DataFrame
    comparison_df = pd.DataFrame(comparison_results)
    
    # Sort models by R2 score (highest to lowest)
    comparison_df = comparison_df.sort_values(by="R2 Score", ascending=False).reset_index(drop=True)
    
    return comparison_df

def run_model_training_pipeline():
    """Orchestrate the model training pipeline."""
    print_section_header("Model Training Pipeline")
    
    # Ensure directories exist
    ensure_directories_exist()
    
    # Load dataset
    df = load_processed_data()
    
    # Split features and target
    X_train, X_test, y_train, y_test = prepare_train_test_split(df)
    
    # Train and evaluate models
    comparison_df = train_and_evaluate_models(X_train, X_test, y_train, y_test)
    
    # Save the comparison metrics table to CSV
    comparison_csv_path = os.path.join(REPORTS_DIR, "model_comparison.csv")
    comparison_df.to_csv(comparison_csv_path, index=False)
    
    # Print the model comparison results
    print_section_header("Model Comparison Results Summary")
    print(comparison_df.to_string(index=False))
    print(f"\n📊 Summary saved to: {comparison_csv_path}")
    
    # Identify the best performing model
    best_model_name = comparison_df.iloc[0]["Model"]
    best_model_r2 = comparison_df.iloc[0]["R2 Score"]
    print(f"\n⭐ Best Model based on R2 Score: {best_model_name} (R2: {best_model_r2:.4f})")
    print("  Next Step: Run model_evaluation.py to select and analyze the best model.")
    
    return comparison_df

if __name__ == "__main__":
    run_model_training_pipeline()
