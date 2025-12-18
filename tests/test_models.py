"""
Tests for Model Module
"""

import pytest
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestModelTrainer:
    """Tests for ModelTrainer class."""
    
    def test_xgboost_training(self):
        """Test XGBoost model training."""
        from src.models.trainer import ModelTrainer
        
        # Create mock data
        np.random.seed(42)
        X_train = np.random.randn(500, 10)
        y_train = np.random.randint(0, 2, 500)
        X_val = np.random.randn(100, 10)
        y_val = np.random.randint(0, 2, 100)
        
        trainer = ModelTrainer()
        result = trainer.train_model(
            model_name='xgboost',
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            params={'n_estimators': 10, 'max_depth': 3}
        )
        
        assert 'model' in result
        assert 'metrics' in result
        assert result['metrics']['val_roc_auc'] >= 0
        assert result['metrics']['val_roc_auc'] <= 1
    
    def test_get_best_model(self):
        """Test getting best model."""
        from src.models.trainer import ModelTrainer
        
        # Create mock data
        np.random.seed(42)
        X_train = np.random.randn(500, 10)
        y_train = np.random.randint(0, 2, 500)
        X_val = np.random.randn(100, 10)
        y_val = np.random.randint(0, 2, 100)
        
        trainer = ModelTrainer()
        
        # Train a single model
        trainer.train_model(
            model_name='xgboost',
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            params={'n_estimators': 10, 'max_depth': 3}
        )
        
        best_name, best_model = trainer.get_best_model()
        
        assert best_name == 'xgboost'
        assert best_model is not None


class TestModelTuner:
    """Tests for ModelTuner class."""
    
    def test_tune_model(self):
        """Test model tuning."""
        from src.models.tuning import ModelTuner
        
        # Create mock data
        np.random.seed(42)
        X_train = np.random.randn(200, 10)
        y_train = np.random.randint(0, 2, 200)
        
        tuner = ModelTuner()
        result = tuner.tune_model(
            model_name='xgboost',
            X_train=X_train,
            y_train=y_train,
            n_trials=3,  # Small number for testing
            timeout=60
        )
        
        assert 'best_params' in result
        assert 'best_value' in result
        assert 'best_model' in result
        assert result['best_value'] >= 0
        assert result['best_value'] <= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
