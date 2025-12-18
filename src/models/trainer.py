"""
Model Training Module
Handles training of multiple ML models with artifact storage.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import logging
import joblib
import json
from datetime import datetime

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import mlflow.lightgbm
import mlflow.catboost

from src.utils.config import load_config, PROJECT_ROOT, setup_logging, get_artifact_path, save_artifact_metadata

logger = logging.getLogger(__name__)


class ModelTrainer:
    """Class for training ML models."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize ModelTrainer with configuration."""
        self.config = load_config(config_path)
        self.training_config = self.config.get('training', {})
        self.mlflow_config = self.config.get('mlflow', {})
        self.paths_config = self.config.get('paths', {})
        
        self.models = {}
        self.training_history = {}
        self.artifact_paths = {}
        
        # Setup MLflow
        self._setup_mlflow()
    
    def _setup_mlflow(self):
        """Setup MLflow tracking."""
        tracking_uri = PROJECT_ROOT / self.mlflow_config.get('tracking_uri', 'mlruns')
        tracking_uri.mkdir(parents=True, exist_ok=True)
        
        mlflow.set_tracking_uri(str(tracking_uri))
        mlflow.set_experiment(self.mlflow_config.get('experiment_name', 'loan_prediction'))
        
        logger.info(f"MLflow tracking URI: {tracking_uri}")
    
    def _get_model(self, model_name: str, params: Dict[str, Any]) -> Any:
        """Get model instance based on name."""
        if model_name == 'xgboost':
            return XGBClassifier(**params, use_label_encoder=False, eval_metric='logloss')
        elif model_name == 'lightgbm':
            return LGBMClassifier(**params)
        elif model_name == 'catboost':
            return CatBoostClassifier(**params)
        else:
            raise ValueError(f"Unknown model: {model_name}")
    
    def _log_model_to_mlflow(self, model_name: str, model: Any, params: Dict[str, Any],
                            metrics: Dict[str, float], artifact_path: Path):
        """Log model to MLflow."""
        if model_name == 'xgboost':
            mlflow.xgboost.log_model(model, "model")
        elif model_name == 'lightgbm':
            mlflow.lightgbm.log_model(model, "model")
        elif model_name == 'catboost':
            mlflow.catboost.log_model(model, "model")
        else:
            mlflow.sklearn.log_model(model, "model")
        
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        
        # Log artifacts
        for file in artifact_path.glob("*.png"):
            mlflow.log_artifact(str(file))
    
    def train_model(self, model_name: str, X_train: np.ndarray, y_train: np.ndarray,
                   X_val: np.ndarray, y_val: np.ndarray, 
                   params: Optional[Dict[str, Any]] = None,
                   feature_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Train a single model.
        
        Args:
            model_name: Name of the model
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            params: Model parameters (overrides config)
            feature_names: List of feature names
            
        Returns:
            Dictionary with training results
        """
        logger.info(f"Training {model_name}...")
        
        # Get parameters
        if params is None:
            model_configs = self.training_config.get('models', [])
            model_config = next((m for m in model_configs if m['name'] == model_name), None)
            if model_config:
                params = model_config.get('params', {})
            else:
                params = {}
        
        # Create artifact directory
        artifact_path = get_artifact_path(model_name, "training")
        self.artifact_paths[model_name] = artifact_path
        plots_dir = artifact_path / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        # Start MLflow run
        with mlflow.start_run(run_name=f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            # Initialize model
            model = self._get_model(model_name, params)
            
            # Train model
            start_time = datetime.now()
            
            if model_name == 'xgboost':
                model.fit(
                    X_train, y_train,
                    eval_set=[(X_train, y_train), (X_val, y_val)],
                    verbose=False
                )
            elif model_name == 'lightgbm':
                model.fit(
                    X_train, y_train,
                    eval_set=[(X_train, y_train), (X_val, y_val)],
                    eval_metric='logloss'
                )
            elif model_name == 'catboost':
                model.fit(
                    X_train, y_train,
                    eval_set=(X_val, y_val),
                    verbose=False
                )
            else:
                model.fit(X_train, y_train)
            
            training_time = (datetime.now() - start_time).total_seconds()
            
            # Get predictions
            y_train_pred = model.predict(X_train)
            y_val_pred = model.predict(X_val)
            y_train_proba = model.predict_proba(X_train)[:, 1]
            y_val_proba = model.predict_proba(X_val)[:, 1]
            
            # Calculate metrics
            train_metrics = {
                'train_accuracy': accuracy_score(y_train, y_train_pred),
                'train_precision': precision_score(y_train, y_train_pred),
                'train_recall': recall_score(y_train, y_train_pred),
                'train_f1': f1_score(y_train, y_train_pred),
                'train_roc_auc': roc_auc_score(y_train, y_train_proba)
            }
            
            val_metrics = {
                'val_accuracy': accuracy_score(y_val, y_val_pred),
                'val_precision': precision_score(y_val, y_val_pred),
                'val_recall': recall_score(y_val, y_val_pred),
                'val_f1': f1_score(y_val, y_val_pred),
                'val_roc_auc': roc_auc_score(y_val, y_val_proba)
            }
            
            all_metrics = {**train_metrics, **val_metrics, 'training_time_seconds': training_time}
            
            # Generate plots
            self._plot_training_curves(model, model_name, plots_dir)
            self._plot_confusion_matrix(y_val, y_val_pred, model_name, plots_dir)
            self._plot_roc_curve(y_val, y_val_proba, model_name, plots_dir)
            self._plot_precision_recall_curve(y_val, y_val_proba, model_name, plots_dir)
            self._plot_feature_importance(model, model_name, feature_names, plots_dir)
            
            # Save model
            model_file = artifact_path / f"{model_name}_model.joblib"
            joblib.dump(model, model_file)
            
            # Save metadata
            metadata = {
                'model_name': model_name,
                'params': params,
                'metrics': all_metrics,
                'training_time': str(datetime.now()),
                'feature_names': feature_names
            }
            save_artifact_metadata(artifact_path, metadata)
            
            # Log to MLflow
            self._log_model_to_mlflow(model_name, model, params, all_metrics, plots_dir)
            
            logger.info(f"{model_name} training completed. Val ROC-AUC: {val_metrics['val_roc_auc']:.4f}")
        
        # Store model
        self.models[model_name] = model
        self.training_history[model_name] = {
            'metrics': all_metrics,
            'artifact_path': str(artifact_path)
        }
        
        return {
            'model': model,
            'metrics': all_metrics,
            'artifact_path': artifact_path
        }
    
    def _plot_training_curves(self, model: Any, model_name: str, save_path: Path) -> None:
        """Plot training curves if available."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        if model_name == 'xgboost':
            results = model.evals_result()
            if results:
                epochs = len(results['validation_0']['logloss'])
                ax.plot(range(epochs), results['validation_0']['logloss'], label='Train')
                ax.plot(range(epochs), results['validation_1']['logloss'], label='Validation')
                ax.set_xlabel('Epoch')
                ax.set_ylabel('Log Loss')
                ax.set_title(f'{model_name} - Training Curves')
                ax.legend()
        
        elif model_name == 'lightgbm':
            results = model.evals_result_
            if results:
                ax.plot(results['training']['binary_logloss'], label='Train')
                ax.plot(results['valid_1']['binary_logloss'], label='Validation')
                ax.set_xlabel('Iteration')
                ax.set_ylabel('Log Loss')
                ax.set_title(f'{model_name} - Training Curves')
                ax.legend()
        
        elif model_name == 'catboost':
            # CatBoost learning curves
            evals_result = model.get_evals_result()
            if evals_result:
                ax.plot(evals_result['learn']['Logloss'], label='Train')
                ax.plot(evals_result['validation']['Logloss'], label='Validation')
                ax.set_xlabel('Iteration')
                ax.set_ylabel('Log Loss')
                ax.set_title(f'{model_name} - Training Curves')
                ax.legend()
        
        plt.tight_layout()
        plt.savefig(save_path / f'{model_name}_training_curves.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Training curves saved to: {save_path / f'{model_name}_training_curves.png'}")
    
    def _plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray, 
                              model_name: str, save_path: Path) -> None:
        """Plot confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title(f'{model_name} - Confusion Matrix')
        
        plt.tight_layout()
        plt.savefig(save_path / f'{model_name}_confusion_matrix.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_roc_curve(self, y_true: np.ndarray, y_proba: np.ndarray,
                       model_name: str, save_path: Path) -> None:
        """Plot ROC curve."""
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc = roc_auc_score(y_true, y_proba)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.4f})')
        ax.plot([0, 1], [0, 1], 'k--', label='Random')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'{model_name} - ROC Curve')
        ax.legend()
        
        plt.tight_layout()
        plt.savefig(save_path / f'{model_name}_roc_curve.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_precision_recall_curve(self, y_true: np.ndarray, y_proba: np.ndarray,
                                    model_name: str, save_path: Path) -> None:
        """Plot Precision-Recall curve."""
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(recall, precision)
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title(f'{model_name} - Precision-Recall Curve')
        
        plt.tight_layout()
        plt.savefig(save_path / f'{model_name}_precision_recall_curve.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_feature_importance(self, model: Any, model_name: str,
                                feature_names: Optional[List[str]], 
                                save_path: Path) -> None:
        """Plot feature importance."""
        try:
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                
                if feature_names is None:
                    feature_names = [f'Feature_{i}' for i in range(len(importances))]
                
                # Get top 20 features
                indices = np.argsort(importances)[-20:]
                
                fig, ax = plt.subplots(figsize=(10, 8))
                ax.barh(range(len(indices)), importances[indices])
                ax.set_yticks(range(len(indices)))
                ax.set_yticklabels([feature_names[i] for i in indices])
                ax.set_xlabel('Importance')
                ax.set_title(f'{model_name} - Top 20 Feature Importance')
                
                plt.tight_layout()
                plt.savefig(save_path / f'{model_name}_feature_importance.png', dpi=150, bbox_inches='tight')
                plt.close()
                
        except Exception as e:
            logger.warning(f"Could not plot feature importance: {e}")
    
    def train_all_models(self, X_train: np.ndarray, y_train: np.ndarray,
                        X_val: np.ndarray, y_val: np.ndarray,
                        feature_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Train all configured models.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            feature_names: List of feature names
            
        Returns:
            Dictionary with all training results
        """
        logger.info("Training all configured models...")
        
        results = {}
        model_configs = self.training_config.get('models', [])
        
        for model_config in model_configs:
            if not model_config.get('enabled', True):
                continue
            
            model_name = model_config['name']
            params = model_config.get('params', {})
            
            try:
                result = self.train_model(
                    model_name=model_name,
                    X_train=X_train,
                    y_train=y_train,
                    X_val=X_val,
                    y_val=y_val,
                    params=params,
                    feature_names=feature_names
                )
                results[model_name] = result
            except Exception as e:
                logger.error(f"Error training {model_name}: {e}")
                results[model_name] = {'error': str(e)}
        
        # Save comparison plot
        self._plot_model_comparison(results)
        
        logger.info("All model training completed!")
        
        return results
    
    def _plot_model_comparison(self, results: Dict[str, Any]) -> None:
        """Plot model comparison."""
        models = []
        val_aucs = []
        val_f1s = []
        
        for model_name, result in results.items():
            if 'error' not in result:
                models.append(model_name)
                val_aucs.append(result['metrics']['val_roc_auc'])
                val_f1s.append(result['metrics']['val_f1'])
        
        if not models:
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # ROC-AUC comparison
        axes[0].bar(models, val_aucs, color='steelblue')
        axes[0].set_ylabel('Validation ROC-AUC')
        axes[0].set_title('Model Comparison - ROC-AUC')
        axes[0].set_ylim(0, 1)
        for i, v in enumerate(val_aucs):
            axes[0].text(i, v + 0.01, f'{v:.4f}', ha='center')
        
        # F1 Score comparison
        axes[1].bar(models, val_f1s, color='darkgreen')
        axes[1].set_ylabel('Validation F1 Score')
        axes[1].set_title('Model Comparison - F1 Score')
        axes[1].set_ylim(0, 1)
        for i, v in enumerate(val_f1s):
            axes[1].text(i, v + 0.01, f'{v:.4f}', ha='center')
        
        plt.tight_layout()
        
        # Save to artifacts
        comparison_dir = PROJECT_ROOT / self.paths_config.get('plots_dir', 'artifacts/plots')
        comparison_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(comparison_dir / 'model_comparison.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Model comparison saved to: {comparison_dir / 'model_comparison.png'}")
    
    def get_best_model(self, metric: str = 'val_roc_auc') -> Tuple[str, Any]:
        """
        Get the best model based on specified metric.
        
        Args:
            metric: Metric to use for comparison
            
        Returns:
            Tuple of (model_name, model)
        """
        best_model_name = None
        best_score = -1
        
        for model_name, history in self.training_history.items():
            score = history['metrics'].get(metric, 0)
            if score > best_score:
                best_score = score
                best_model_name = model_name
        
        if best_model_name:
            return best_model_name, self.models[best_model_name]
        
        return None, None
    
    def run(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray, y_val: np.ndarray,
            feature_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Run complete training pipeline.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            feature_names: List of feature names
            
        Returns:
            Dictionary with training results
        """
        logger.info("Starting model training pipeline...")
        
        results = self.train_all_models(X_train, y_train, X_val, y_val, feature_names)
        
        # Get best model
        best_model_name, best_model = self.get_best_model()
        logger.info(f"Best model: {best_model_name}")
        
        # Save best model separately
        if best_model is not None:
            models_dir = PROJECT_ROOT / self.paths_config.get('models_dir', 'artifacts/models')
            models_dir.mkdir(parents=True, exist_ok=True)
            
            best_model_path = models_dir / "best_model.joblib"
            joblib.dump(best_model, best_model_path)
            
            # Save best model info
            best_model_info = {
                'model_name': best_model_name,
                'metrics': self.training_history[best_model_name]['metrics'],
                'artifact_path': self.training_history[best_model_name]['artifact_path']
            }
            
            with open(models_dir / "best_model_info.json", 'w') as f:
                json.dump(best_model_info, f, indent=2)
            
            logger.info(f"Best model saved to: {best_model_path}")
        
        logger.info("Model training pipeline completed!")
        
        return {
            'results': results,
            'best_model_name': best_model_name,
            'best_model': best_model,
            'training_history': self.training_history
        }


if __name__ == "__main__":
    setup_logging("model_training")
    
    # Load processed data
    config = load_config()
    processed_dir = PROJECT_ROOT / config['paths']['processed_data']
    
    X_train = np.load(processed_dir / "X_train.npy")
    y_train = np.load(processed_dir / "y_train.npy")
    X_val = np.load(processed_dir / "X_val.npy")
    y_val = np.load(processed_dir / "y_val.npy")
    
    # Load feature names
    feature_names = joblib.load(processed_dir.parent / "artifacts" / "preprocessing_preprocessing_*" / "feature_names.joblib")
    
    # Train models
    trainer = ModelTrainer()
    results = trainer.run(X_train, y_train, X_val, y_val, feature_names)
    
    print("\n=== Training Summary ===")
    for model_name, result in results['results'].items():
        if 'error' not in result:
            print(f"{model_name}: Val ROC-AUC = {result['metrics']['val_roc_auc']:.4f}")
    print(f"\nBest Model: {results['best_model_name']}")
