"""
Utility functions for data processing and model operations
"""
import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from app.config import MODEL_FILE, MODEL_METADATA_FILE, DATA_FILE


def load_data(file_path: Optional[Path] = None) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load and prepare data for training
    
    Args:
        file_path: Path to CSV file. If None, uses default from config
        
    Returns:
        Tuple of (X, y) where X is features and y is target
    """
    if file_path is None:
        file_path = DATA_FILE
    
    df = pd.read_csv(file_path)
    
    # Target is first column (is_canceled), features are rest
    X = df.iloc[:, 1:]
    y = df.iloc[:, 0]
    
    return X, y


def save_model(model: xgb.XGBClassifier, metadata: Dict) -> None:
    """
    Save trained model and metadata
    
    Args:
        model: Trained XGBoost classifier
        metadata: Dictionary containing model metadata (params, accuracy, etc.)
    """
    # Save model
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(model, f)
    
    # Save metadata
    with open(MODEL_METADATA_FILE, 'w') as f:
        json.dump(metadata, f, indent=4)
    
    print(f"Model saved to {MODEL_FILE}")
    print(f"Metadata saved to {MODEL_METADATA_FILE}")


def load_model() -> Tuple[xgb.XGBClassifier, Dict]:
    """
    Load saved model and metadata
    
    Returns:
        Tuple of (model, metadata)
    """
    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_FILE}. Please train the model first.")
    
    # Load model
    with open(MODEL_FILE, 'rb') as f:
        model = pickle.load(f)
    
    # Load metadata
    metadata = {}
    if MODEL_METADATA_FILE.exists():
        with open(MODEL_METADATA_FILE, 'r') as f:
            metadata = json.load(f)
    
    return model, metadata


def validate_input_data(df: pd.DataFrame, expected_columns: Optional[List[str]] = None) -> Tuple[bool, str]:
    """
    Validate input data for prediction
    
    Args:
        df: Input dataframe
        expected_columns: List of expected column names (optional)
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if df.empty:
        return False, "DataFrame is empty"
    
    # Check for required number of columns (52 features)
    if df.shape[1] != 52:
        return False, f"Expected 52 features, got {df.shape[1]}"
    
    # Try to convert all columns to numeric to check if they're convertible
    # This handles cases where columns have numeric string names or string values
    try:
        # Create a copy to test conversion
        test_df = df.copy()
        for col in test_df.columns:
            test_df[col] = pd.to_numeric(test_df[col], errors='coerce')
        
        # Check for missing values after conversion
        if test_df.isnull().any().any():
            # Check if original had missing values or if conversion failed
            if df.isnull().any().any():
                return False, "Data contains missing values"
            # If conversion created NaNs, it means some values are non-numeric
            return False, "Data contains non-numeric values that cannot be converted"
    except Exception as e:
        return False, f"Error validating data: {str(e)}"
    
    return True, ""


def prepare_prediction_data(df: pd.DataFrame, feature_names: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Prepare data for prediction (ensure correct column order and types)
    
    Args:
        df: Input dataframe
        feature_names: List of expected feature names from model metadata (optional)
        
    Returns:
        Prepared dataframe with correct column names and order
    """
    # Make a copy to avoid modifying original
    df = df.copy()
    
    # Ensure numeric types first (in case column names are numeric strings)
    # Convert all columns to numeric, coercing errors to NaN
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Fill any NaN values with 0
    df = df.fillna(0)
    
    # If feature names are provided, rename and reorder columns
    if feature_names is not None and len(feature_names) == df.shape[1]:
        # Rename columns to match expected feature names
        # This handles cases where columns have numeric names or different names
        df.columns = feature_names
        # Reorder columns to match expected order (important for XGBoost)
        df = df[feature_names]
    elif df.shape[1] == 52:
        # If no feature names provided but we have 52 columns,
        # try to infer if columns are numeric strings and need renaming
        # Otherwise, assume columns are in correct order
        # Note: Without feature_names, XGBoost may fail if column names don't match
        pass
    
    # Ensure all values are float
    df = df.astype(float)
    
    return df


def predict_batch(model: xgb.XGBClassifier, X: pd.DataFrame) -> np.ndarray:
    """
    Make predictions on a batch of data
    
    Args:
        model: Trained XGBoost classifier
        X: Feature dataframe
        
    Returns:
        Array of predictions
    """
    predictions = model.predict(X)
    return predictions


def predict_proba_batch(model: xgb.XGBClassifier, X: pd.DataFrame) -> np.ndarray:
    """
    Get prediction probabilities for a batch of data
    
    Args:
        model: Trained XGBoost classifier
        X: Feature dataframe
        
    Returns:
        Array of prediction probabilities
    """
    probabilities = model.predict_proba(X)
    return probabilities

