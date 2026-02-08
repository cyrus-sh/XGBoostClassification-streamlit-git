"""
Training script for XGBoost Hotel Bookings Classification Model
"""
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from app.config import (
    RANDOM_STATE, TEST_SIZE, CV_FOLDS, HYPERPARAMETER_GRID,
    N_ITER, VERBOSE, MODEL_DIR
)
from app.utils import load_data, save_model


def train_model():
    """
    Train XGBoost model with hyperparameter tuning and save the best model
    """
    print("=" * 60)
    print("Starting Model Training")
    print("=" * 60)
    
    # Load data
    print("\n1. Loading data...")
    X, y = load_data()
    print(f"   Data shape: {X.shape}")
    print(f"   Target distribution:\n{y.value_counts()}")
    
    # Split data
    print("\n2. Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"   Train set: {X_train.shape}")
    print(f"   Test set: {X_test.shape}")
    
    # Initialize base classifier
    print("\n3. Initializing XGBoost classifier...")
    xgb_clf = xgb.XGBClassifier(random_state=RANDOM_STATE)
    
    # Hyperparameter tuning with RandomizedSearchCV
    print("\n4. Starting hyperparameter tuning with RandomizedSearchCV...")
    print(f"   CV folds: {CV_FOLDS}")
    print(f"   Number of iterations: {N_ITER}")
    print(f"   This may take a few minutes...")
    
    xgb_rs = RandomizedSearchCV(
        estimator=xgb_clf,
        param_distributions=HYPERPARAMETER_GRID,
        cv=CV_FOLDS,
        n_iter=N_ITER,
        verbose=VERBOSE,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        scoring='accuracy'
    )
    
    xgb_rs.fit(X_train, y_train)
    
    # Get best model
    best_model = xgb_rs.best_estimator_
    best_params = xgb_rs.best_params_
    best_score = xgb_rs.best_score_
    
    print("\n" + "=" * 60)
    print("Hyperparameter Tuning Results")
    print("=" * 60)
    print(f"Best parameters: {best_params}")
    print(f"Best CV accuracy: {best_score:.6f}")
    
    # Evaluate on test set
    print("\n5. Evaluating on test set...")
    y_pred = best_model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)
    
    print(f"   Test accuracy: {test_accuracy:.6f}")
    
    # Classification report
    print("\n6. Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Not Canceled', 'Canceled']))
    
    # Confusion matrix
    print("\n7. Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    # Feature importance
    print("\n8. Top 10 Most Important Features:")
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)
    print(feature_importance.head(10).to_string(index=False))
    
    # Prepare metadata
    metadata = {
        'best_parameters': {k: float(v) if isinstance(v, (np.integer, np.floating)) else v 
                           for k, v in best_params.items()},
        'best_cv_accuracy': float(best_score),
        'test_accuracy': float(test_accuracy),
        'n_features': int(X.shape[1]),
        'n_train_samples': int(X_train.shape[0]),
        'n_test_samples': int(X_test.shape[0]),
        'feature_names': X.columns.tolist(),
        'random_state': RANDOM_STATE,
        'test_size': TEST_SIZE
    }
    
    # Save model and metadata
    print("\n9. Saving model and metadata...")
    save_model(best_model, metadata)
    
    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print("=" * 60)
    
    return best_model, metadata


if __name__ == "__main__":
    train_model()

