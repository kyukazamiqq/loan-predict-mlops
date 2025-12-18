"""
Tests for Data Module
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.ingestion import DataIngestion
from src.data.preprocessing import DataPreprocessor


class TestDataIngestion:
    """Tests for DataIngestion class."""
    
    def test_load_data(self):
        """Test data loading."""
        ingestion = DataIngestion()
        
        # This will fail if data file doesn't exist, which is expected
        try:
            df = ingestion.load_data()
            assert isinstance(df, pd.DataFrame)
            assert len(df) > 0
        except FileNotFoundError:
            pytest.skip("Data file not found")
    
    def test_validate_data(self):
        """Test data validation."""
        ingestion = DataIngestion()
        
        # Create mock data
        df = pd.DataFrame({
            'loan_status': [0, 1, 1, 0],
            'age': [25, 30, 35, 40],
            'occupation_status': ['Employed', 'Self-Employed', 'Employed', 'Student'],
            'annual_income': [50000, 60000, 70000, 80000]
        })
        
        result = ingestion.validate_data(df)
        assert result == True
    
    def test_split_data(self):
        """Test data splitting."""
        ingestion = DataIngestion()
        
        # Create mock data
        np.random.seed(42)
        df = pd.DataFrame({
            'loan_status': np.random.randint(0, 2, 1000),
            'feature1': np.random.randn(1000),
            'feature2': np.random.randn(1000)
        })
        
        train_df, val_df, test_df = ingestion.split_data(df)
        
        # Check shapes
        total = len(train_df) + len(val_df) + len(test_df)
        assert total == len(df)
        
        # Check proportions (approximately)
        assert len(test_df) / len(df) < 0.25  # Test should be around 20%


class TestDataPreprocessor:
    """Tests for DataPreprocessor class."""
    
    def test_fit_transform(self):
        """Test fit and transform."""
        preprocessor = DataPreprocessor()
        
        # Create mock data
        np.random.seed(42)
        df = pd.DataFrame({
            'customer_id': [f'CUST{i}' for i in range(100)],
            'loan_status': np.random.randint(0, 2, 100),
            'age': np.random.randint(20, 60, 100),
            'annual_income': np.random.uniform(20000, 100000, 100),
            'occupation_status': np.random.choice(['Employed', 'Self-Employed', 'Student'], 100),
            'product_type': np.random.choice(['Credit Card', 'Personal Loan'], 100)
        })
        
        X, y = preprocessor.fit_transform(df)
        
        assert X is not None
        assert y is not None
        assert len(X) == len(y)
        assert X.shape[0] == 100
    
    def test_transform_consistency(self):
        """Test transform consistency."""
        preprocessor = DataPreprocessor()
        
        # Create mock data
        np.random.seed(42)
        df_train = pd.DataFrame({
            'customer_id': [f'CUST{i}' for i in range(100)],
            'loan_status': np.random.randint(0, 2, 100),
            'age': np.random.randint(20, 60, 100),
            'annual_income': np.random.uniform(20000, 100000, 100),
            'occupation_status': np.random.choice(['Employed', 'Self-Employed'], 100)
        })
        
        df_test = pd.DataFrame({
            'customer_id': [f'CUST{i}' for i in range(50)],
            'loan_status': np.random.randint(0, 2, 50),
            'age': np.random.randint(20, 60, 50),
            'annual_income': np.random.uniform(20000, 100000, 50),
            'occupation_status': np.random.choice(['Employed', 'Self-Employed'], 50)
        })
        
        # Fit on train, transform both
        X_train, _ = preprocessor.fit_transform(df_train)
        X_test, _ = preprocessor.transform(df_test)
        
        # Same number of features
        assert X_train.shape[1] == X_test.shape[1]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
