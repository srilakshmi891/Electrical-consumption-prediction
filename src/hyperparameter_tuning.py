# ============================================================
# hyperparameter_tuning.py — Model Hyperparameter Optimization
# ============================================================
# PURPOSE:
# Performs hyperparameter tuning on the selected best model (Random Forest)
# using RandomizedSearchCV to optimize predictive capability.
# Saves the final optimized model to models/best_model.joblib for production.
#
# USAGE:
#   python src/hyperparameter_tuning.py
# ============================================================

# --- Standard Library Imports ---
import os
import sys
import time

# --- Third-Party Imports ---
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --- Add project root to Python path ---
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --- Local Imports ---
from src.utils import (
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    TARGET_COLUMN,
    RANDOM_STATE,
    print_section_header,
    ensure_directories_exist
)
from src.model_training import prepare_train_test_split, load_processed_data

def run_hyperparameter_tuning():
    """Run RandomizedSearchCV to optimize the XGBoost Regressor."""
    print_section_header("Step 7: Hyperparameter Tuning")
    
    # Load and partition dataset
    df = load_processed_data()
    X_train, X_test, y_train, y_test = prepare_train_test_split(df)
    
    # Initialize the baseline XGBoost Regressor
    xgb_baseline = XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    
    # Define hyperparameter grid for RandomizedSearchCV
    param_grid = {
        'n_estimators': [50, 100, 150, 200],       # Number of gradient boosted trees
        'learning_rate': [0.01, 0.05, 0.1, 0.2],   # Step size shrinkage to prevent overfitting
        'max_depth': [3, 5, 7, 9],                 # Maximum depth of a tree
        'subsample': [0.7, 0.8, 0.9, 1.0],         # Subsample ratio of the training instances
        'colsample_bytree': [0.7, 0.8, 0.9, 1.0]   # Subsample ratio of columns when constructing each tree
    }
    
    print("\n🎯 Hyperparameter Search Parameters:")
    for param, options in param_grid.items():
        print(f"   - {param}: {options}")
        
    # Setup RandomizedSearchCV
    # n_iter=10 means 10 random combinations will be evaluated
    # cv=3 means 3-fold cross validation
    xgb_random = RandomizedSearchCV(
        estimator=xgb_baseline,
        param_distributions=param_grid,
        n_iter=10,
        cv=3,
        verbose=1,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        scoring='r2'
    )
    
    print("\n🚀 Executing Randomized Search CV (30 total fits in parallel)...")
    start_time = time.time()
    xgb_random.fit(X_train, y_train)
    tuning_time = time.time() - start_time
    
    print(f"✅ Search complete in {tuning_time:.2f} seconds.")
    print(f"   - Best Parameters Found: {xgb_random.best_params_}")
    print(f"   - Best CV R2 Score: {xgb_random.best_score_:.6f}")
    
    # Evaluate Tuned Model vs Baseline Model
    print_section_header("Comparing Tuned Model vs Baseline Model")
    
    # 1. Baseline Performance
    baseline_model_path = os.path.join(MODELS_DIR, "xgboost.joblib")
    if os.path.exists(baseline_model_path):
        xgb_baseline_loaded = joblib.load(baseline_model_path)
    else:
        xgb_baseline_loaded = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=RANDOM_STATE, n_jobs=-1)
        xgb_baseline_loaded.fit(X_train, y_train)
        
    y_pred_baseline = xgb_baseline_loaded.predict(X_test)
    r2_baseline = r2_score(y_test, y_pred_baseline)
    rmse_baseline = np.sqrt(mean_squared_error(y_test, y_pred_baseline))
    
    # 2. Tuned Performance
    best_xgb_model = xgb_random.best_estimator_
    y_pred_tuned = best_xgb_model.predict(X_test)
    r2_tuned = r2_score(y_test, y_pred_tuned)
    rmse_tuned = np.sqrt(mean_squared_error(y_test, y_pred_tuned))
    
    print(f"  Baseline Model:")
    print(f"    - R2 Score: {r2_baseline:.6f}")
    print(f"    - RMSE:     {rmse_baseline:.6f} kWh")
    
    print(f"\n  Optimized Tuned Model:")
    print(f"    - R2 Score: {r2_tuned:.6f}")
    print(f"    - RMSE:     {rmse_tuned:.6f} kWh")
    
    # Check if tuning improved the model
    r2_diff = r2_tuned - r2_baseline
    rmse_diff = rmse_baseline - rmse_tuned
    print(f"\n📈 Optimization Variance Results:")
    print(f"   - R2 Delta  : {r2_diff:+.6f}")
    print(f"   - RMSE Delta: {rmse_diff:+.6f} kWh")
    
    # 3. Save the Best Optimized Model
    # We overwrite best_model.joblib with the optimal tuned model
    best_model_path = os.path.join(MODELS_DIR, "best_model.joblib")
    joblib.dump(best_xgb_model, best_model_path)
    print(f"\n💾 Saved best optimized model: {best_model_path}")
    
    print_section_header("Hyperparameter Tuning Complete")
    print("  Optimized parameters have been saved in the final model.")
    print("  Next Step: Run app/streamlit_app.py to build the UI.")

if __name__ == "__main__":
    ensure_directories_exist()
    run_hyperparameter_tuning()
