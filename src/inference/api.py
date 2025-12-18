"""
Online Inference API using FastAPI
Provides REST API for model predictions.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional, List
import logging
import joblib
import json
from datetime import datetime
import sys

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.utils.config import load_config, PROJECT_ROOT, setup_logging

logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Loan Prediction API",
    description="MLOps API for loan status prediction",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and preprocessor
model = None
preprocessor = None
feature_names = None
config = None


# Pydantic models for request/response
class LoanApplication(BaseModel):
    """Single loan application input."""
    age: int = Field(..., ge=18, le=100, description="Age of the applicant")
    occupation_status: str = Field(..., description="Employment status")
    years_employed: float = Field(..., ge=0, description="Years of employment")
    annual_income: float = Field(..., ge=0, description="Annual income")
    credit_score: int = Field(..., ge=300, le=850, description="Credit score")
    credit_history_years: float = Field(..., ge=0, description="Years of credit history")
    savings_assets: float = Field(..., ge=0, description="Savings and assets")
    current_debt: float = Field(..., ge=0, description="Current debt")
    defaults_on_file: int = Field(..., ge=0, description="Number of defaults on file")
    delinquencies_last_2yrs: int = Field(..., ge=0, description="Delinquencies in last 2 years")
    derogatory_marks: int = Field(..., ge=0, description="Derogatory marks")
    product_type: str = Field(..., description="Type of loan product")
    loan_intent: str = Field(..., description="Purpose of loan")
    loan_amount: float = Field(..., ge=0, description="Loan amount requested")
    interest_rate: float = Field(..., ge=0, description="Interest rate")
    debt_to_income_ratio: float = Field(..., ge=0, description="Debt to income ratio")
    loan_to_income_ratio: float = Field(..., ge=0, description="Loan to income ratio")
    payment_to_income_ratio: float = Field(..., ge=0, description="Payment to income ratio")

    class Config:
        schema_extra = {
            "example": {
                "age": 35,
                "occupation_status": "Employed",
                "years_employed": 5.5,
                "annual_income": 55000,
                "credit_score": 680,
                "credit_history_years": 8.0,
                "savings_assets": 15000,
                "current_debt": 10000,
                "defaults_on_file": 0,
                "delinquencies_last_2yrs": 0,
                "derogatory_marks": 0,
                "product_type": "Personal Loan",
                "loan_intent": "Debt Consolidation",
                "loan_amount": 25000,
                "interest_rate": 12.5,
                "debt_to_income_ratio": 0.18,
                "loan_to_income_ratio": 0.45,
                "payment_to_income_ratio": 0.15
            }
        }


class BatchLoanApplications(BaseModel):
    """Batch of loan applications."""
    applications: List[LoanApplication]


class PredictionResponse(BaseModel):
    """Prediction response for single application."""
    prediction: int = Field(..., description="Predicted loan status (0: Rejected, 1: Approved)")
    probability: float = Field(..., description="Probability of approval")
    confidence: str = Field(..., description="Confidence level")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")


class BatchPredictionResponse(BaseModel):
    """Prediction response for batch applications."""
    predictions: List[Dict[str, Any]]
    total_applications: int
    approved_count: int
    rejected_count: int
    processing_time_ms: float


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    preprocessor_loaded: bool
    timestamp: str


class ModelInfoResponse(BaseModel):
    """Model information response."""
    model_type: str
    feature_names: List[str]
    n_features: int
    model_loaded_at: str


def load_model_and_preprocessor():
    """Load model and preprocessor at startup."""
    global model, preprocessor, feature_names, config
    
    try:
        config = load_config()
        paths_config = config.get('paths', {})
        
        # Load model
        models_dir = PROJECT_ROOT / paths_config.get('models_dir', 'artifacts/models')
        model_path = models_dir / "best_model.joblib"
        
        if model_path.exists():
            model = joblib.load(model_path)
            logger.info(f"Model loaded from: {model_path}")
        else:
            # Try to load tuned model
            tuned_model_path = models_dir / "best_tuned_model.joblib"
            if tuned_model_path.exists():
                model = joblib.load(tuned_model_path)
                logger.info(f"Tuned model loaded from: {tuned_model_path}")
            else:
                logger.warning("No model found!")
        
        # Load preprocessor
        artifacts_dir = PROJECT_ROOT / paths_config.get('artifacts_dir', 'artifacts')
        preprocessor_dirs = list(artifacts_dir.glob("preprocessing_*"))
        
        if preprocessor_dirs:
            latest_preprocessor = sorted(preprocessor_dirs)[-1]
            preprocessor_path = latest_preprocessor / "preprocessor.joblib"
            feature_names_path = latest_preprocessor / "feature_names.joblib"
            
            if preprocessor_path.exists():
                preprocessor = joblib.load(preprocessor_path)
                logger.info(f"Preprocessor loaded from: {preprocessor_path}")
            
            if feature_names_path.exists():
                feature_names = joblib.load(feature_names_path)
                logger.info(f"Feature names loaded: {len(feature_names)} features")
        else:
            logger.warning("No preprocessor found!")
            
    except Exception as e:
        logger.error(f"Error loading model/preprocessor: {e}")


def get_confidence_level(probability: float) -> str:
    """Get confidence level based on probability."""
    if probability >= 0.9 or probability <= 0.1:
        return "Very High"
    elif probability >= 0.75 or probability <= 0.25:
        return "High"
    elif probability >= 0.6 or probability <= 0.4:
        return "Medium"
    else:
        return "Low"


def application_to_dataframe(application: LoanApplication) -> pd.DataFrame:
    """Convert application to DataFrame."""
    data = {
        'customer_id': ['API_REQUEST'],
        'age': [application.age],
        'occupation_status': [application.occupation_status],
        'years_employed': [application.years_employed],
        'annual_income': [application.annual_income],
        'credit_score': [application.credit_score],
        'credit_history_years': [application.credit_history_years],
        'savings_assets': [application.savings_assets],
        'current_debt': [application.current_debt],
        'defaults_on_file': [application.defaults_on_file],
        'delinquencies_last_2yrs': [application.delinquencies_last_2yrs],
        'derogatory_marks': [application.derogatory_marks],
        'product_type': [application.product_type],
        'loan_intent': [application.loan_intent],
        'loan_amount': [application.loan_amount],
        'interest_rate': [application.interest_rate],
        'debt_to_income_ratio': [application.debt_to_income_ratio],
        'loan_to_income_ratio': [application.loan_to_income_ratio],
        'payment_to_income_ratio': [application.payment_to_income_ratio]
    }
    
    return pd.DataFrame(data)


@app.on_event("startup")
async def startup_event():
    """Load model and preprocessor on startup."""
    load_model_and_preprocessor()


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint."""
    return {
        "message": "Welcome to Loan Prediction API",
        "docs_url": "/docs",
        "health_check": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if model is not None else "degraded",
        model_loaded=model is not None,
        preprocessor_loaded=preprocessor is not None,
        timestamp=str(datetime.now())
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
async def get_model_info():
    """Get model information."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return ModelInfoResponse(
        model_type=type(model).__name__,
        feature_names=feature_names if feature_names else [],
        n_features=len(feature_names) if feature_names else 0,
        model_loaded_at=str(datetime.now())
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(application: LoanApplication):
    """
    Make prediction for a single loan application.
    
    Returns the predicted loan status and probability of approval.
    """
    if model is None or preprocessor is None:
        raise HTTPException(status_code=503, detail="Model or preprocessor not loaded")
    
    import time
    start_time = time.time()
    
    try:
        # Convert to DataFrame
        df = application_to_dataframe(application)
        
        # Remove id column before preprocessing
        df_features = df.drop(columns=['customer_id'], errors='ignore')
        
        # Preprocess - preprocessor is ColumnTransformer, returns only X
        X = preprocessor.transform(df_features)
        
        # Predict
        prediction = int(model.predict(X)[0])
        probability = float(model.predict_proba(X)[0, 1])
        
        processing_time = (time.time() - start_time) * 1000
        
        return PredictionResponse(
            prediction=prediction,
            probability=round(probability, 4),
            confidence=get_confidence_level(probability),
            processing_time_ms=round(processing_time, 2)
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_batch(batch: BatchLoanApplications):
    """
    Make predictions for a batch of loan applications.
    
    Returns predictions for all applications with summary statistics.
    """
    if model is None or preprocessor is None:
        raise HTTPException(status_code=503, detail="Model or preprocessor not loaded")
    
    import time
    start_time = time.time()
    
    try:
        predictions = []
        
        for i, application in enumerate(batch.applications):
            df = application_to_dataframe(application)
            df_features = df.drop(columns=['customer_id'], errors='ignore')
            X = preprocessor.transform(df_features)
            
            prediction = int(model.predict(X)[0])
            probability = float(model.predict_proba(X)[0, 1])
            
            predictions.append({
                'index': i,
                'prediction': prediction,
                'probability': round(probability, 4),
                'confidence': get_confidence_level(probability),
                'status': 'Approved' if prediction == 1 else 'Rejected'
            })
        
        processing_time = (time.time() - start_time) * 1000
        
        approved_count = sum(1 for p in predictions if p['prediction'] == 1)
        rejected_count = len(predictions) - approved_count
        
        return BatchPredictionResponse(
            predictions=predictions,
            total_applications=len(predictions),
            approved_count=approved_count,
            rejected_count=rejected_count,
            processing_time_ms=round(processing_time, 2)
        )
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/explain", tags=["Prediction"])
async def predict_with_explanation(application: LoanApplication):
    """
    Make prediction with feature importance explanation.
    """
    if model is None or preprocessor is None:
        raise HTTPException(status_code=503, detail="Model or preprocessor not loaded")
    
    try:
        # Convert to DataFrame
        df = application_to_dataframe(application)
        
        # Remove id column before preprocessing
        df_features = df.drop(columns=['customer_id'], errors='ignore')
        
        # Preprocess - preprocessor is ColumnTransformer, returns only X
        X = preprocessor.transform(df_features)
        
        # Predict
        prediction = int(model.predict(X)[0])
        probability = float(model.predict_proba(X)[0, 1])
        
        # Get feature importance
        explanation = {}
        if hasattr(model, 'feature_importances_') and feature_names:
            importances = model.feature_importances_
            top_indices = np.argsort(importances)[-10:][::-1]
            explanation['top_features'] = [
                {
                    'feature': feature_names[i],
                    'importance': round(float(importances[i]), 4)
                }
                for i in top_indices
            ]
        
        return {
            'prediction': prediction,
            'probability': round(probability, 4),
            'confidence': get_confidence_level(probability),
            'status': 'Approved' if prediction == 1 else 'Rejected',
            'explanation': explanation
        }
        
    except Exception as e:
        logger.error(f"Prediction with explanation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model/reload", tags=["Model"])
async def reload_model():
    """Reload model and preprocessor."""
    try:
        load_model_and_preprocessor()
        return {
            "status": "success",
            "message": "Model and preprocessor reloaded successfully",
            "model_loaded": model is not None,
            "preprocessor_loaded": preprocessor is not None
        }
    except Exception as e:
        logger.error(f"Error reloading model: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics", tags=["Monitoring"])
async def get_metrics():
    """Get API metrics and statistics."""
    return {
        "status": "healthy" if model is not None else "degraded",
        "model_info": {
            "type": type(model).__name__ if model else None,
            "loaded": model is not None
        },
        "preprocessor_loaded": preprocessor is not None,
        "timestamp": str(datetime.now())
    }


# For running with uvicorn
if __name__ == "__main__":
    import uvicorn
    
    setup_logging("api")
    
    inference_config = load_config().get('inference', {})
    host = inference_config.get('host', '0.0.0.0')
    port = inference_config.get('port', 8000)
    
    uvicorn.run(app, host=host, port=port)
