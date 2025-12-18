"""
Data Ingestion Module
Handles loading raw data from various sources.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
import logging

from src.utils.config import load_config, PROJECT_ROOT, setup_logging

logger = logging.getLogger(__name__)


class DataIngestion:
    """Class for data ingestion operations."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize DataIngestion with configuration."""
        self.config = load_config(config_path)
        self.data_config = self.config.get('data', {})
        self.paths_config = self.config.get('paths', {})
        
    def load_data(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """
        Load data from CSV file.
        
        Args:
            file_path: Path to the data file. If None, uses config path.
            
        Returns:
            DataFrame with loaded data
        """
        if file_path is None:
            file_path = PROJECT_ROOT / self.paths_config.get('raw_data', 'data/production_data.csv')
        else:
            file_path = Path(file_path)
            
        logger.info(f"Loading data from: {file_path}")
        
        if not file_path.exists():
            raise FileNotFoundError(f"Data file not found: {file_path}")
        
        df = pd.read_csv(file_path)
        logger.info(f"Data loaded successfully. Shape: {df.shape}")
        
        return df
    
    def validate_data(self, df: pd.DataFrame) -> bool:
        """
        Validate loaded data for required columns and data types.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            True if validation passes
        """
        logger.info("Validating data...")
        
        # Check for required columns
        target_col = self.data_config.get('target_column', 'loan_status')
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in data")
        
        # Check categorical columns
        categorical_cols = self.data_config.get('categorical_columns', [])
        for col in categorical_cols:
            if col not in df.columns:
                logger.warning(f"Categorical column '{col}' not found in data")
        
        # Check numerical columns
        numerical_cols = self.data_config.get('numerical_columns', [])
        for col in numerical_cols:
            if col not in df.columns:
                logger.warning(f"Numerical column '{col}' not found in data")
        
        # Check for duplicates
        duplicates = df.duplicated().sum()
        if duplicates > 0:
            logger.warning(f"Found {duplicates} duplicate rows")
        
        # Check for missing values
        missing = df.isnull().sum().sum()
        if missing > 0:
            logger.warning(f"Found {missing} missing values")
        
        logger.info("Data validation completed")
        return True
    
    def split_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train, validation, and test sets.
        
        Args:
            df: DataFrame to split
            
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        from sklearn.model_selection import train_test_split
        
        test_size = self.data_config.get('test_size', 0.2)
        val_size = self.data_config.get('validation_size', 0.1)
        random_state = self.data_config.get('random_state', 42)
        
        # First split: train+val and test
        train_val_df, test_df = train_test_split(
            df, 
            test_size=test_size, 
            random_state=random_state,
            stratify=df[self.data_config.get('target_column', 'loan_status')]
        )
        
        # Second split: train and val
        val_ratio = val_size / (1 - test_size)
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=val_ratio,
            random_state=random_state,
            stratify=train_val_df[self.data_config.get('target_column', 'loan_status')]
        )
        
        logger.info(f"Data split - Train: {train_df.shape}, Val: {val_df.shape}, Test: {test_df.shape}")
        
        return train_df, val_df, test_df
    
    def save_splits(self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
        """
        Save split datasets to processed data directory.
        
        Args:
            train_df: Training DataFrame
            val_df: Validation DataFrame
            test_df: Test DataFrame
        """
        processed_dir = PROJECT_ROOT / self.paths_config.get('processed_data', 'data/processed')
        processed_dir.mkdir(parents=True, exist_ok=True)
        
        train_df.to_csv(processed_dir / "train.csv", index=False)
        val_df.to_csv(processed_dir / "val.csv", index=False)
        test_df.to_csv(processed_dir / "test.csv", index=False)
        
        logger.info(f"Split data saved to: {processed_dir}")
    
    def run(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Run the complete data ingestion pipeline.
        
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        logger.info("Starting data ingestion pipeline...")
        
        # Load data
        df = self.load_data()
        
        # Validate data
        self.validate_data(df)
        
        # Split data
        train_df, val_df, test_df = self.split_data(df)
        
        # Save splits
        self.save_splits(train_df, val_df, test_df)
        
        logger.info("Data ingestion pipeline completed successfully!")
        
        return train_df, val_df, test_df


if __name__ == "__main__":
    setup_logging("data_ingestion")
    
    ingestion = DataIngestion()
    train_df, val_df, test_df = ingestion.run()
    
    print(f"\nTrain shape: {train_df.shape}")
    print(f"Val shape: {val_df.shape}")
    print(f"Test shape: {test_df.shape}")
