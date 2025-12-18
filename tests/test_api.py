"""
Tests for API Module
"""

import pytest
from fastapi.testclient import TestClient
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.inference.api import app

client = TestClient(app)


class TestAPIEndpoints:
    """Tests for API endpoints."""
    
    def test_root_endpoint(self):
        """Test root endpoint."""
        response = client.get("/")
        assert response.status_code == 200
        assert "message" in response.json()
    
    def test_health_endpoint(self):
        """Test health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "preprocessor_loaded" in data
    
    def test_predict_endpoint_without_model(self):
        """Test predict endpoint when model is not loaded."""
        test_data = {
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
        
        response = client.post("/predict", json=test_data)
        # Will return 503 if model not loaded, 200 if loaded
        assert response.status_code in [200, 503]
    
    def test_metrics_endpoint(self):
        """Test metrics endpoint."""
        response = client.get("/metrics")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data


class TestAPIValidation:
    """Tests for API input validation."""
    
    def test_invalid_age(self):
        """Test invalid age validation."""
        test_data = {
            "age": 10,  # Too young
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
        
        response = client.post("/predict", json=test_data)
        assert response.status_code == 422  # Validation error
    
    def test_missing_field(self):
        """Test missing required field."""
        test_data = {
            "age": 35,
            # Missing other required fields
        }
        
        response = client.post("/predict", json=test_data)
        assert response.status_code == 422  # Validation error


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
