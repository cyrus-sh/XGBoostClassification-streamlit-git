"""
Configuration file for the Hotel Bookings Classification App
"""
import os
from pathlib import Path

# Base directory
BASE_DIR = Path(__file__).parent.parent

# Data paths
DATA_DIR = BASE_DIR
DATA_FILE = DATA_DIR / "hotel_bookings_clean.csv"

# Model paths
MODEL_DIR = BASE_DIR / "app" / "models"
MODEL_FILE = MODEL_DIR / "best_xgboost_model.pkl"
MODEL_METADATA_FILE = MODEL_DIR / "model_metadata.json"

# Training parameters
RANDOM_STATE = 123
TEST_SIZE = 0.33
CV_FOLDS = 3

# Hyperparameter search space
HYPERPARAMETER_GRID = {
    'max_depth': list(range(3, 12)),
    'alpha': [0, 0.001, 0.01, 0.1, 1],
    'subsample': [0.5, 0.75, 1],
    'learning_rate': [round(x, 4) for x in [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]],
    'n_estimators': [10, 25, 40, 50, 100]
}

# RandomizedSearchCV parameters
N_ITER = 20  # Number of parameter settings sampled
VERBOSE = 2

# Ensure directories exist
MODEL_DIR.mkdir(parents=True, exist_ok=True)

