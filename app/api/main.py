"""
FastAPI application for Hotel Bookings Classification
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.utils import load_model, validate_input_data, prepare_prediction_data, predict_batch, predict_proba_batch

app = FastAPI(
    title="Hotel Bookings Classification API",
    description="API for predicting hotel booking cancellations using XGBoost",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model on startup
model = None
model_metadata = None


@app.on_event("startup")
async def load_model_on_startup():
    """Load the trained model when the API starts"""
    global model, model_metadata
    try:
        model, model_metadata = load_model()
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Warning: Could not load model: {e}")
        print("Please train the model first using: python app/training/train.py")


class PredictionRequest(BaseModel):
    """Request model for single prediction"""
    features: List[float]


class BatchPredictionRequest(BaseModel):
    """Request model for batch predictions"""
    data: List[List[float]]


class PredictionResponse(BaseModel):
    """Response model for predictions"""
    prediction: int
    probability: float
    probability_class_0: float
    probability_class_1: float


class BatchPredictionResponse(BaseModel):
    """Response model for batch predictions"""
    predictions: List[Dict[str, Any]]
    total: int


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Hotel Bookings Classification API",
        "version": "1.0.0",
        "status": "running"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "healthy", "model_loaded": True}


@app.get("/model/info")
async def get_model_info():
    """Get model information and metadata"""
    if model is None or model_metadata is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_type": "XGBoost Classifier",
        "metadata": model_metadata
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict_single(request: PredictionRequest):
    """
    Predict cancellation for a single booking record
    
    Args:
        request: PredictionRequest with features list
        
    Returns:
        PredictionResponse with prediction and probabilities
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please train the model first.")
    
    try:
        # Convert to DataFrame
        features_array = np.array(request.features).reshape(1, -1)
        df = pd.DataFrame(features_array)
        
        # Validate
        is_valid, error_msg = validate_input_data(df)
        if not is_valid:
            raise HTTPException(status_code=400, detail=error_msg)
        
        # Prepare data
        df = prepare_prediction_data(df)
        
        # Predict
        prediction = predict_batch(model, df)[0]
        probabilities = predict_proba_batch(model, df)[0]
        
        return PredictionResponse(
            prediction=int(prediction),
            probability=float(probabilities[int(prediction)]),
            probability_class_0=float(probabilities[0]),
            probability_class_1=float(probabilities[1])
        )
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch_endpoint(request: BatchPredictionRequest):
    """
    Predict cancellations for multiple booking records
    
    Args:
        request: BatchPredictionRequest with list of feature lists
        
    Returns:
        BatchPredictionResponse with list of predictions
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please train the model first.")
    
    try:
        # Convert to DataFrame
        df = pd.DataFrame(request.data)
        
        # Validate
        is_valid, error_msg = validate_input_data(df)
        if not is_valid:
            raise HTTPException(status_code=400, detail=error_msg)
        
        # Prepare data
        df = prepare_prediction_data(df)
        
        # Predict
        predictions = predict_batch(model, df)
        probabilities = predict_proba_batch(model, df)
        
        # Format results
        results = []
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            results.append({
                "record_id": i + 1,
                "prediction": int(pred),
                "prediction_label": "Canceled" if int(pred) == 1 else "Not Canceled",
                "probability": float(prob[int(pred)]),
                "probability_class_0": float(prob[0]),
                "probability_class_1": float(prob[1])
            })
        
        return BatchPredictionResponse(
            predictions=results,
            total=len(results)
        )
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Batch prediction error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

