"""
Data Preprocessing Module
Handles data cleaning, encoding, scaling, and feature engineering.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
import logging
import joblib

from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from src.utils.config import load_config, PROJECT_ROOT, setup_logging, get_artifact_path

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Class for data preprocessing operations."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize DataPreprocessor with configuration."""
        self.config = load_config(config_path)
        self.data_config = self.config.get('data', {})
        self.preprocessing_config = self.config.get('preprocessing', {})
        self.paths_config = self.config.get('paths', {})
        
        self.preprocessor = None
        self.label_encoders = {}
        self.feature_names = None
        self.artifact_path = None
        
    def _get_scaler(self):
        """Get scaler based on configuration."""
        scaling_method = self.preprocessing_config.get('scaling_method', 'standard')
        
        if scaling_method == 'standard':
            return StandardScaler()
        elif scaling_method == 'minmax':
            return MinMaxScaler()
        elif scaling_method == 'robust':
            return RobustScaler()
        else:
            return StandardScaler()
    
    def _get_numerical_columns(self, df: pd.DataFrame) -> List[str]:
        """Get numerical columns from config or detect from DataFrame."""
        numerical_cols = self.data_config.get('numerical_columns', [])
        existing_cols = [col for col in numerical_cols if col in df.columns]
        
        if not existing_cols:
            existing_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            # Remove target and id columns
            target_col = self.data_config.get('target_column', 'loan_status')
            id_col = self.data_config.get('id_column', 'customer_id')
            existing_cols = [col for col in existing_cols if col not in [target_col, id_col]]
        
        return existing_cols
    
    def _get_categorical_columns(self, df: pd.DataFrame) -> List[str]:
        """Get categorical columns from config or detect from DataFrame."""
        categorical_cols = self.data_config.get('categorical_columns', [])
        existing_cols = [col for col in categorical_cols if col in df.columns]
        
        if not existing_cols:
            existing_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
            # Remove id column
            id_col = self.data_config.get('id_column', 'customer_id')
            existing_cols = [col for col in existing_cols if col != id_col]
        
        return existing_cols
    
    def fit(self, df: pd.DataFrame) -> 'DataPreprocessor':
        """
        Fit the preprocessor on training data.
        
        Args:
            df: Training DataFrame
            
        Returns:
            self
        """
        logger.info("Fitting preprocessor...")
        
        numerical_cols = self._get_numerical_columns(df)
        categorical_cols = self._get_categorical_columns(df)
        
        logger.info(f"Numerical columns: {numerical_cols}")
        logger.info(f"Categorical columns: {categorical_cols}")
        
        # Create preprocessing pipelines
        numerical_pipeline = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', self._get_scaler())
        ])
        
        categorical_pipeline = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        # Combine pipelines
        transformers = []
        if numerical_cols:
            transformers.append(('numerical', numerical_pipeline, numerical_cols))
        if categorical_cols:
            transformers.append(('categorical', categorical_pipeline, categorical_cols))
        
        self.preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder='drop'
        )
        
        # Remove target and id columns for fitting
        target_col = self.data_config.get('target_column', 'loan_status')
        id_col = self.data_config.get('id_column', 'customer_id')
        
        feature_df = df.drop(columns=[col for col in [target_col, id_col] if col in df.columns])
        
        # Fit preprocessor
        self.preprocessor.fit(feature_df)
        
        # Get feature names after transformation
        self.feature_names = self._get_feature_names(numerical_cols, categorical_cols, feature_df)
        
        logger.info(f"Preprocessor fitted. Output features: {len(self.feature_names)}")
        
        return self
    
    def _get_feature_names(self, numerical_cols: List[str], categorical_cols: List[str], 
                          df: pd.DataFrame) -> List[str]:
        """Get feature names after transformation."""
        feature_names = []
        
        # Numerical features keep their names
        feature_names.extend(numerical_cols)
        
        # Get one-hot encoded feature names
        if categorical_cols:
            encoder = self.preprocessor.named_transformers_['categorical'].named_steps['encoder']
            cat_feature_names = encoder.get_feature_names_out(categorical_cols)
            feature_names.extend(cat_feature_names)
        
        return feature_names
    
    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Transform data using fitted preprocessor.
        
        Args:
            df: DataFrame to transform
            
        Returns:
            Tuple of (X_transformed, y)
        """
        if self.preprocessor is None:
            raise ValueError("Preprocessor not fitted. Call fit() first.")
        
        logger.info(f"Transforming data with shape: {df.shape}")
        
        target_col = self.data_config.get('target_column', 'loan_status')
        id_col = self.data_config.get('id_column', 'customer_id')
        
        # Get target if exists
        y = None
        if target_col in df.columns:
            y = df[target_col].values
        
        # Remove target and id columns
        feature_df = df.drop(columns=[col for col in [target_col, id_col] if col in df.columns])
        
        # Transform
        X = self.preprocessor.transform(feature_df)
        
        logger.info(f"Transformed data shape: {X.shape}")
        
        return X, y
    
    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Fit and transform data.
        
        Args:
            df: DataFrame to fit and transform
            
        Returns:
            Tuple of (X_transformed, y)
        """
        self.fit(df)
        return self.transform(df)
    
    def save(self, path: Optional[Path] = None) -> Path:
        """
        Save preprocessor to disk.
        
        Args:
            path: Path to save preprocessor. If None, uses artifact path.
            
        Returns:
            Path where preprocessor was saved
        """
        if path is None:
            if self.artifact_path is None:
                self.artifact_path = get_artifact_path("preprocessing", "preprocessing")
            path = self.artifact_path
        
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        # Save preprocessor
        preprocessor_file = path / "preprocessor.joblib"
        joblib.dump(self.preprocessor, preprocessor_file)
        
        # Save feature names
        feature_names_file = path / "feature_names.joblib"
        joblib.dump(self.feature_names, feature_names_file)
        
        # Save config used
        config_file = path / "preprocessing_config.joblib"
        joblib.dump({
            'data_config': self.data_config,
            'preprocessing_config': self.preprocessing_config
        }, config_file)
        
        logger.info(f"Preprocessor saved to: {path}")
        
        return path
    
    def load(self, path: Path) -> 'DataPreprocessor':
        """
        Load preprocessor from disk.
        
        Args:
            path: Path to load preprocessor from
            
        Returns:
            self
        """
        path = Path(path)
        
        # Load preprocessor
        preprocessor_file = path / "preprocessor.joblib"
        self.preprocessor = joblib.load(preprocessor_file)
        
        # Load feature names
        feature_names_file = path / "feature_names.joblib"
        self.feature_names = joblib.load(feature_names_file)
        
        logger.info(f"Preprocessor loaded from: {path}")
        
        return self
    
    def get_feature_importance_names(self) -> List[str]:
        """Get feature names for feature importance analysis."""
        return self.feature_names
    
    def run(self, train_df: pd.DataFrame, val_df: pd.DataFrame, 
            test_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Run complete preprocessing pipeline.
        
        Args:
            train_df: Training DataFrame
            val_df: Validation DataFrame
            test_df: Test DataFrame
            
        Returns:
            Dictionary with preprocessed data
        """
        logger.info("Starting preprocessing pipeline...")
        
        # Create artifact directory
        self.artifact_path = get_artifact_path("preprocessing", "preprocessing")
        
        # Fit on training data and transform all sets
        X_train, y_train = self.fit_transform(train_df)
        X_val, y_val = self.transform(val_df)
        X_test, y_test = self.transform(test_df)
        
        # Save preprocessor
        self.save()
        
        # Save processed data
        processed_dir = PROJECT_ROOT / self.paths_config.get('processed_data', 'data/processed')
        processed_dir.mkdir(parents=True, exist_ok=True)
        
        np.save(processed_dir / "X_train.npy", X_train)
        np.save(processed_dir / "y_train.npy", y_train)
        np.save(processed_dir / "X_val.npy", X_val)
        np.save(processed_dir / "y_val.npy", y_val)
        np.save(processed_dir / "X_test.npy", X_test)
        np.save(processed_dir / "y_test.npy", y_test)
        
        logger.info(f"Processed data saved to: {processed_dir}")
        logger.info("Preprocessing pipeline completed successfully!")
        
        return {
            'X_train': X_train,
            'y_train': y_train,
            'X_val': X_val,
            'y_val': y_val,
            'X_test': X_test,
            'y_test': y_test,
            'feature_names': self.feature_names,
            'preprocessor_path': self.artifact_path
        }


if __name__ == "__main__":
    setup_logging("preprocessing")
    
    # Load split data
    from src.data.ingestion import DataIngestion
    
    ingestion = DataIngestion()
    train_df, val_df, test_df = ingestion.run()
    
    # Run preprocessing
    preprocessor = DataPreprocessor()
    result = preprocessor.run(train_df, val_df, test_df)
    
    print("\n=== Preprocessing Summary ===")
    print(f"X_train shape: {result['X_train'].shape}")
    print(f"X_val shape: {result['X_val'].shape}")
    print(f"X_test shape: {result['X_test'].shape}")
    print(f"Number of features: {len(result['feature_names'])}")
