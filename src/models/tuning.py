"""
Model Tuning Module
Handles hyperparameter optimization using Optuna.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List, Callable
import logging
import joblib
import json
from datetime import datetime

import matplotlib.pyplot as plt
import optuna
from optuna.visualization import plot_optimization_history, plot_param_importances

from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

import mlflow
import mlflow.sklearn

from src.utils.config import load_config, PROJECT_ROOT, setup_logging, get_artifact_path, save_artifact_metadata

logger = logging.getLogger(__name__)


class ModelTuner:
    """Class for hyperparameter tuning using Optuna."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize ModelTuner with configuration."""
        self.config = load_config(config_path)
        self.tuning_config = self.config.get('tuning', {})
        self.paths_config = self.config.get('paths', {})
        self.data_config = self.config.get('data', {})
        
        self.best_params = {}
        self.best_models = {}
        self.studies = {}
        self.artifact_paths = {}
    
    def _get_xgboost_params(self, trial: optuna.Trial) -> Dict[str, Any]:
        """Get XGBoost hyperparameters for optimization."""
        return {
            'n_estimators': trial.suggest_int('n_estimators', 50, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'gamma': trial.suggest_float('gamma', 0, 5),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'random_state': self.data_config.get('random_state', 42),
            'use_label_encoder': False,
            'eval_metric': 'logloss'
        }
    
    def _get_lightgbm_params(self, trial: optuna.Trial) -> Dict[str, Any]:
        """Get LightGBM hyperparameters for optimization."""
        return {
            'n_estimators': trial.suggest_int('n_estimators', 50, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 20, 150),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'random_state': self.data_config.get('random_state', 42),
            'verbose': -1
        }
    
    def _get_catboost_params(self, trial: optuna.Trial) -> Dict[str, Any]:
        """Get CatBoost hyperparameters for optimization."""
        return {
            'iterations': trial.suggest_int('iterations', 50, 500),
            'depth': trial.suggest_int('depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-8, 10.0, log=True),
            'bagging_temperature': trial.suggest_float('bagging_temperature', 0, 1),
            'random_strength': trial.suggest_float('random_strength', 0, 10),
            'border_count': trial.suggest_int('border_count', 32, 255),
            'random_seed': self.data_config.get('random_state', 42),
            'verbose': 0
        }
    
    def _get_model_class(self, model_name: str):
        """Get model class based on name."""
        if model_name == 'xgboost':
            return XGBClassifier
        elif model_name == 'lightgbm':
            return LGBMClassifier
        elif model_name == 'catboost':
            return CatBoostClassifier
        else:
            raise ValueError(f"Unknown model: {model_name}")
    
    def _get_param_function(self, model_name: str) -> Callable:
        """Get parameter generation function for model."""
        if model_name == 'xgboost':
            return self._get_xgboost_params
        elif model_name == 'lightgbm':
            return self._get_lightgbm_params
        elif model_name == 'catboost':
            return self._get_catboost_params
        else:
            raise ValueError(f"Unknown model: {model_name}")
    
    def tune_model(self, model_name: str, X_train: np.ndarray, y_train: np.ndarray,
                   n_trials: Optional[int] = None, timeout: Optional[int] = None) -> Dict[str, Any]:
        """
        Tune hyperparameters for a single model.
        
        Args:
            model_name: Name of the model to tune
            X_train: Training features
            y_train: Training labels
            n_trials: Number of optimization trials
            timeout: Maximum time in seconds
            
        Returns:
            Dictionary with tuning results
        """
        logger.info(f"Starting hyperparameter tuning for {model_name}...")
        
        # Get config values
        if n_trials is None:
            n_trials = self.tuning_config.get('n_trials', 50)
        if timeout is None:
            timeout = self.tuning_config.get('timeout', 3600)
        
        cv_folds = self.tuning_config.get('cv_folds', 5)
        scoring = self.tuning_config.get('scoring', 'roc_auc')
        
        # Create artifact directory
        artifact_path = get_artifact_path(model_name, "tuning")
        self.artifact_paths[model_name] = artifact_path
        plots_dir = artifact_path / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        # Get model class and param function
        model_class = self._get_model_class(model_name)
        param_function = self._get_param_function(model_name)
        
        # Define objective function
        def objective(trial):
            params = param_function(trial)
            model = model_class(**params)
            
            cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, 
                               random_state=self.data_config.get('random_state', 42))
            
            scores = cross_val_score(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
            
            return scores.mean()
        
        # Create and run study
        study = optuna.create_study(
            direction='maximize',
            study_name=f"{model_name}_tuning",
            sampler=optuna.samplers.TPESampler(seed=self.data_config.get('random_state', 42))
        )
        
        # Add callback for logging
        def callback(study, trial):
            if trial.number % 10 == 0:
                logger.info(f"Trial {trial.number}: Best value = {study.best_value:.4f}")
        
        study.optimize(objective, n_trials=n_trials, timeout=timeout, callbacks=[callback])
        
        # Store results
        self.studies[model_name] = study
        self.best_params[model_name] = study.best_params
        
        # Train best model
        best_params_full = param_function(study.best_trial)
        best_model = model_class(**best_params_full)
        best_model.fit(X_train, y_train)
        self.best_models[model_name] = best_model
        
        # Generate plots
        self._plot_optimization_history(study, model_name, plots_dir)
        self._plot_param_importance(study, model_name, plots_dir)
        self._plot_param_distributions(study, model_name, plots_dir)
        
        # Save results
        results = {
            'best_params': study.best_params,
            'best_value': study.best_value,
            'n_trials': len(study.trials),
            'study_name': study.study_name
        }
        
        # Save best model
        model_file = artifact_path / f"{model_name}_tuned_model.joblib"
        joblib.dump(best_model, model_file)
        
        # Save metadata
        metadata = {
            'model_name': model_name,
            'best_params': study.best_params,
            'best_score': study.best_value,
            'n_trials': len(study.trials),
            'tuning_time': str(datetime.now()),
            'cv_folds': cv_folds,
            'scoring': scoring
        }
        save_artifact_metadata(artifact_path, metadata)
        
        # Save trials history
        trials_df = study.trials_dataframe()
        trials_df.to_csv(artifact_path / 'trials_history.csv', index=False)
        
        logger.info(f"{model_name} tuning completed. Best score: {study.best_value:.4f}")
        logger.info(f"Best params: {study.best_params}")
        
        return {
            'best_params': study.best_params,
            'best_value': study.best_value,
            'best_model': best_model,
            'study': study,
            'artifact_path': artifact_path
        }
    
    def _plot_optimization_history(self, study: optuna.Study, model_name: str, 
                                   save_path: Path) -> None:
        """Plot optimization history."""
        try:
            fig = optuna.visualization.matplotlib.plot_optimization_history(study)
            plt.title(f'{model_name} - Optimization History')
            plt.tight_layout()
            plt.savefig(save_path / f'{model_name}_optimization_history.png', dpi=150, bbox_inches='tight')
            plt.close()
        except Exception as e:
            logger.warning(f"Could not plot optimization history: {e}")
            
            # Fallback to manual plotting
            fig, ax = plt.subplots(figsize=(10, 6))
            trials = [t.number for t in study.trials]
            values = [t.value for t in study.trials]
            best_values = [max(values[:i+1]) for i in range(len(values))]
            
            ax.plot(trials, values, 'b-', alpha=0.5, label='Trial Value')
            ax.plot(trials, best_values, 'r-', linewidth=2, label='Best Value')
            ax.set_xlabel('Trial')
            ax.set_ylabel('Objective Value')
            ax.set_title(f'{model_name} - Optimization History')
            ax.legend()
            
            plt.tight_layout()
            plt.savefig(save_path / f'{model_name}_optimization_history.png', dpi=150, bbox_inches='tight')
            plt.close()
    
    def _plot_param_importance(self, study: optuna.Study, model_name: str,
                               save_path: Path) -> None:
        """Plot parameter importance."""
        try:
            fig = optuna.visualization.matplotlib.plot_param_importances(study)
            plt.title(f'{model_name} - Parameter Importance')
            plt.tight_layout()
            plt.savefig(save_path / f'{model_name}_param_importance.png', dpi=150, bbox_inches='tight')
            plt.close()
        except Exception as e:
            logger.warning(f"Could not plot parameter importance: {e}")
    
    def _plot_param_distributions(self, study: optuna.Study, model_name: str,
                                  save_path: Path) -> None:
        """Plot parameter distributions from trials."""
        try:
            trials_df = study.trials_dataframe()
            param_cols = [col for col in trials_df.columns if col.startswith('params_')]
            
            if len(param_cols) == 0:
                return
            
            n_params = min(len(param_cols), 9)
            n_cols = 3
            n_rows = (n_params + n_cols - 1) // n_cols
            
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
            axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 and n_cols == 1 else axes
            
            for i, col in enumerate(param_cols[:n_params]):
                param_name = col.replace('params_', '')
                axes[i].hist(trials_df[col].dropna(), bins=20, edgecolor='black', alpha=0.7)
                axes[i].set_xlabel(param_name)
                axes[i].set_ylabel('Count')
                axes[i].set_title(f'Distribution of {param_name}')
            
            for j in range(n_params, len(axes)):
                axes[j].set_visible(False)
            
            plt.tight_layout()
            plt.savefig(save_path / f'{model_name}_param_distributions.png', dpi=150, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            logger.warning(f"Could not plot parameter distributions: {e}")
    
    def tune_all_models(self, X_train: np.ndarray, y_train: np.ndarray,
                       models: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Tune all specified models.
        
        Args:
            X_train: Training features
            y_train: Training labels
            models: List of model names to tune. If None, tunes all available.
            
        Returns:
            Dictionary with all tuning results
        """
        if models is None:
            models = ['xgboost', 'lightgbm', 'catboost']
        
        logger.info(f"Tuning models: {models}")
        
        results = {}
        for model_name in models:
            try:
                result = self.tune_model(model_name, X_train, y_train)
                results[model_name] = result
            except Exception as e:
                logger.error(f"Error tuning {model_name}: {e}")
                results[model_name] = {'error': str(e)}
        
        # Save comparison
        self._save_tuning_comparison(results)
        
        return results
    
    def _save_tuning_comparison(self, results: Dict[str, Any]) -> None:
        """Save tuning comparison results."""
        comparison = {}
        
        for model_name, result in results.items():
            if 'error' not in result:
                comparison[model_name] = {
                    'best_score': result['best_value'],
                    'best_params': result['best_params']
                }
        
        # Save to file
        reports_dir = PROJECT_ROOT / self.paths_config.get('reports_dir', 'artifacts/reports')
        reports_dir.mkdir(parents=True, exist_ok=True)
        
        with open(reports_dir / 'tuning_comparison.json', 'w') as f:
            json.dump(comparison, f, indent=2)
        
        logger.info(f"Tuning comparison saved to: {reports_dir / 'tuning_comparison.json'}")
    
    def get_best_model(self, metric: str = 'best_value') -> tuple:
        """
        Get the best tuned model.
        
        Args:
            metric: Metric to use for comparison
            
        Returns:
            Tuple of (model_name, model, params)
        """
        best_model_name = None
        best_score = -1
        
        for model_name, study in self.studies.items():
            score = study.best_value
            if score > best_score:
                best_score = score
                best_model_name = model_name
        
        if best_model_name:
            return (
                best_model_name,
                self.best_models[best_model_name],
                self.best_params[best_model_name]
            )
        
        return None, None, None
    
    def run(self, X_train: np.ndarray, y_train: np.ndarray,
            models: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Run complete tuning pipeline.
        
        Args:
            X_train: Training features
            y_train: Training labels
            models: List of models to tune
            
        Returns:
            Dictionary with tuning results
        """
        logger.info("Starting hyperparameter tuning pipeline...")
        
        results = self.tune_all_models(X_train, y_train, models)
        
        # Get best tuned model
        best_model_name, best_model, best_params = self.get_best_model()
        
        if best_model:
            logger.info(f"Best tuned model: {best_model_name}")
            
            # Save best tuned model
            models_dir = PROJECT_ROOT / self.paths_config.get('models_dir', 'artifacts/models')
            models_dir.mkdir(parents=True, exist_ok=True)
            
            best_model_path = models_dir / "best_tuned_model.joblib"
            joblib.dump(best_model, best_model_path)
            
            # Save best model info
            best_model_info = {
                'model_name': best_model_name,
                'best_params': best_params,
                'best_score': self.studies[best_model_name].best_value,
                'artifact_path': str(self.artifact_paths[best_model_name])
            }
            
            with open(models_dir / "best_tuned_model_info.json", 'w') as f:
                json.dump(best_model_info, f, indent=2)
            
            logger.info(f"Best tuned model saved to: {best_model_path}")
        
        logger.info("Hyperparameter tuning pipeline completed!")
        
        return {
            'results': results,
            'best_model_name': best_model_name,
            'best_model': best_model,
            'best_params': best_params
        }


if __name__ == "__main__":
    setup_logging("model_tuning")
    
    # Load processed data
    config = load_config()
    processed_dir = PROJECT_ROOT / config['paths']['processed_data']
    
    X_train = np.load(processed_dir / "X_train.npy")
    y_train = np.load(processed_dir / "y_train.npy")
    
    # Run tuning
    tuner = ModelTuner()
    results = tuner.run(X_train, y_train)
    
    print("\n=== Tuning Summary ===")
    for model_name, result in results['results'].items():
        if 'error' not in result:
            print(f"{model_name}: Best CV Score = {result['best_value']:.4f}")
    print(f"\nBest Tuned Model: {results['best_model_name']}")
