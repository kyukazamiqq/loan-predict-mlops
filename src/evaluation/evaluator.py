"""
Model Evaluation Module
Comprehensive evaluation metrics and visualizations.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List
import logging
import joblib
import json
from datetime import datetime

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, average_precision_score,
    log_loss, brier_score_loss, matthews_corrcoef, cohen_kappa_score
)
from sklearn.calibration import calibration_curve

from src.utils.config import load_config, PROJECT_ROOT, setup_logging, get_artifact_path, save_artifact_metadata

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Class for comprehensive model evaluation."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize ModelEvaluator with configuration."""
        self.config = load_config(config_path)
        self.evaluation_config = self.config.get('evaluation', {})
        self.paths_config = self.config.get('paths', {})
        
        self.evaluation_results = {}
        self.artifact_path = None
    
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                         y_proba: np.ndarray) -> Dict[str, float]:
        """
        Calculate comprehensive evaluation metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities
            
        Returns:
            Dictionary with all metrics
        """
        metrics = {
            # Basic metrics
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            
            # AUC metrics
            'roc_auc': roc_auc_score(y_true, y_proba),
            'average_precision': average_precision_score(y_true, y_proba),
            
            # Additional metrics
            'log_loss': log_loss(y_true, y_proba),
            'brier_score': brier_score_loss(y_true, y_proba),
            'mcc': matthews_corrcoef(y_true, y_pred),
            'cohen_kappa': cohen_kappa_score(y_true, y_pred),
            
            # Class-specific metrics
            'precision_class_0': precision_score(y_true, y_pred, pos_label=0, zero_division=0),
            'recall_class_0': recall_score(y_true, y_pred, pos_label=0, zero_division=0),
            'f1_class_0': f1_score(y_true, y_pred, pos_label=0, zero_division=0),
            
            'precision_class_1': precision_score(y_true, y_pred, pos_label=1, zero_division=0),
            'recall_class_1': recall_score(y_true, y_pred, pos_label=1, zero_division=0),
            'f1_class_1': f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        }
        
        return metrics
    
    def get_classification_report(self, y_true: np.ndarray, y_pred: np.ndarray) -> str:
        """Get formatted classification report."""
        return classification_report(y_true, y_pred, target_names=['Rejected (0)', 'Approved (1)'])
    
    def get_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """Get confusion matrix."""
        return confusion_matrix(y_true, y_pred)
    
    def evaluate_model(self, model: Any, X: np.ndarray, y: np.ndarray,
                      model_name: str = "model", dataset_name: str = "test") -> Dict[str, Any]:
        """
        Evaluate a single model.
        
        Args:
            model: Trained model
            X: Features
            y: True labels
            model_name: Name of the model
            dataset_name: Name of the dataset (train, val, test)
            
        Returns:
            Dictionary with evaluation results
        """
        logger.info(f"Evaluating {model_name} on {dataset_name} set...")
        
        # Get predictions
        y_pred = model.predict(X)
        y_proba = model.predict_proba(X)[:, 1]
        
        # Calculate metrics
        metrics = self.calculate_metrics(y, y_pred, y_proba)
        
        # Get classification report
        report = self.get_classification_report(y, y_pred)
        
        # Get confusion matrix
        cm = self.get_confusion_matrix(y, y_pred)
        
        results = {
            'metrics': metrics,
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'y_true': y.tolist(),
            'y_pred': y_pred.tolist(),
            'y_proba': y_proba.tolist()
        }
        
        return results
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                             model_name: str, save_path: Path) -> None:
        """Plot confusion matrix with detailed annotations."""
        cm = confusion_matrix(y_true, y_pred)
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Raw counts
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                   xticklabels=['Rejected (0)', 'Approved (1)'],
                   yticklabels=['Rejected (0)', 'Approved (1)'])
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('Actual')
        axes[0].set_title(f'{model_name} - Confusion Matrix (Counts)')
        
        # Normalized
        sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues', ax=axes[1],
                   xticklabels=['Rejected (0)', 'Approved (1)'],
                   yticklabels=['Rejected (0)', 'Approved (1)'])
        axes[1].set_xlabel('Predicted')
        axes[1].set_ylabel('Actual')
        axes[1].set_title(f'{model_name} - Confusion Matrix (Normalized)')
        
        plt.tight_layout()
        plt.savefig(save_path / f'{model_name}_confusion_matrix_detailed.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_roc_curve(self, y_true: np.ndarray, y_proba: np.ndarray,
                      model_name: str, save_path: Path) -> None:
        """Plot ROC curve with detailed information."""
        fpr, tpr, thresholds = roc_curve(y_true, y_proba)
        auc = roc_auc_score(y_true, y_proba)
        
        # Find optimal threshold (Youden's J statistic)
        j_scores = tpr - fpr
        optimal_idx = np.argmax(j_scores)
        optimal_threshold = thresholds[optimal_idx]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        ax.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC Curve (AUC = {auc:.4f})')
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
        ax.scatter([fpr[optimal_idx]], [tpr[optimal_idx]], c='red', s=100, 
                  label=f'Optimal Threshold = {optimal_threshold:.3f}', zorder=5)
        
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title(f'{model_name} - ROC Curve', fontsize=14)
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Add AUC annotation
        ax.text(0.6, 0.2, f'AUC = {auc:.4f}', fontsize=14, 
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        plt.savefig(save_path / f'{model_name}_roc_curve_detailed.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        return optimal_threshold
    
    def plot_precision_recall_curve(self, y_true: np.ndarray, y_proba: np.ndarray,
                                    model_name: str, save_path: Path) -> None:
        """Plot Precision-Recall curve."""
        precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
        ap = average_precision_score(y_true, y_proba)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        ax.plot(recall, precision, 'b-', linewidth=2, label=f'PR Curve (AP = {ap:.4f})')
        ax.axhline(y=y_true.mean(), color='r', linestyle='--', label=f'Baseline (Positive Rate = {y_true.mean():.2%})')
        
        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title(f'{model_name} - Precision-Recall Curve', fontsize=14)
        ax.legend(loc='lower left', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path / f'{model_name}_precision_recall_curve.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_calibration_curve(self, y_true: np.ndarray, y_proba: np.ndarray,
                               model_name: str, save_path: Path) -> None:
        """Plot calibration curve."""
        prob_true, prob_pred = calibration_curve(y_true, y_proba, n_bins=10)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Calibration plot
        axes[0].plot([0, 1], [0, 1], 'k--', label='Perfectly Calibrated')
        axes[0].plot(prob_pred, prob_true, 's-', label=model_name)
        axes[0].set_xlabel('Mean Predicted Probability')
        axes[0].set_ylabel('Fraction of Positives')
        axes[0].set_title(f'{model_name} - Calibration Curve')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Histogram of predicted probabilities
        axes[1].hist(y_proba, bins=50, edgecolor='black', alpha=0.7)
        axes[1].set_xlabel('Predicted Probability')
        axes[1].set_ylabel('Count')
        axes[1].set_title(f'{model_name} - Distribution of Predictions')
        
        plt.tight_layout()
        plt.savefig(save_path / f'{model_name}_calibration_curve.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_threshold_analysis(self, y_true: np.ndarray, y_proba: np.ndarray,
                               model_name: str, save_path: Path) -> None:
        """Plot threshold analysis showing metrics at different thresholds."""
        thresholds = np.arange(0.1, 1.0, 0.05)
        
        precisions = []
        recalls = []
        f1_scores = []
        accuracies = []
        
        for thresh in thresholds:
            y_pred_thresh = (y_proba >= thresh).astype(int)
            precisions.append(precision_score(y_true, y_pred_thresh, zero_division=0))
            recalls.append(recall_score(y_true, y_pred_thresh, zero_division=0))
            f1_scores.append(f1_score(y_true, y_pred_thresh, zero_division=0))
            accuracies.append(accuracy_score(y_true, y_pred_thresh))
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.plot(thresholds, precisions, 'b-', linewidth=2, label='Precision')
        ax.plot(thresholds, recalls, 'g-', linewidth=2, label='Recall')
        ax.plot(thresholds, f1_scores, 'r-', linewidth=2, label='F1 Score')
        ax.plot(thresholds, accuracies, 'm-', linewidth=2, label='Accuracy')
        
        ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5, label='Default Threshold (0.5)')
        
        ax.set_xlabel('Threshold', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title(f'{model_name} - Threshold Analysis', fontsize=14)
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        
        plt.tight_layout()
        plt.savefig(save_path / f'{model_name}_threshold_analysis.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_metrics_summary(self, metrics: Dict[str, float], model_name: str,
                            save_path: Path) -> None:
        """Plot summary of key metrics."""
        key_metrics = {
            'Accuracy': metrics['accuracy'],
            'Precision': metrics['precision'],
            'Recall': metrics['recall'],
            'F1 Score': metrics['f1_score'],
            'ROC-AUC': metrics['roc_auc'],
            'MCC': metrics['mcc']
        }
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bars = ax.bar(key_metrics.keys(), key_metrics.values(), color='steelblue', edgecolor='black')
        
        # Add value labels
        for bar, value in zip(bars, key_metrics.values()):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                   f'{value:.4f}', ha='center', va='bottom', fontsize=10)
        
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title(f'{model_name} - Evaluation Metrics Summary', fontsize=14)
        ax.set_ylim([0, 1.1])
        ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='Random Baseline')
        ax.legend()
        
        plt.tight_layout()
        plt.savefig(save_path / f'{model_name}_metrics_summary.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def run(self, model: Any, X_test: np.ndarray, y_test: np.ndarray,
           model_name: str = "model", X_train: Optional[np.ndarray] = None,
           y_train: Optional[np.ndarray] = None, X_val: Optional[np.ndarray] = None,
           y_val: Optional[np.ndarray] = None,
           feature_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Run complete evaluation pipeline.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test labels
            model_name: Name of the model
            X_train: Optional training features
            y_train: Optional training labels
            X_val: Optional validation features  
            y_val: Optional validation labels
            feature_names: Optional list of feature names
            
        Returns:
            Dictionary with evaluation results
        """
        logger.info(f"Starting evaluation pipeline for {model_name}...")
        
        # Create artifact directory
        self.artifact_path = get_artifact_path(model_name, "evaluation")
        plots_dir = self.artifact_path / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        # Evaluate on test set
        test_results = self.evaluate_model(model, X_test, y_test, model_name, "test")
        
        # Extract arrays for plotting
        y_true = np.array(test_results['y_true'])
        y_pred = np.array(test_results['y_pred'])
        y_proba = np.array(test_results['y_proba'])
        
        # Generate all plots
        logger.info("Generating evaluation plots...")
        self.plot_confusion_matrix(y_true, y_pred, model_name, plots_dir)
        optimal_threshold = self.plot_roc_curve(y_true, y_proba, model_name, plots_dir)
        self.plot_precision_recall_curve(y_true, y_proba, model_name, plots_dir)
        self.plot_calibration_curve(y_true, y_proba, model_name, plots_dir)
        self.plot_threshold_analysis(y_true, y_proba, model_name, plots_dir)
        self.plot_metrics_summary(test_results['metrics'], model_name, plots_dir)
        
        # Evaluate on train and val sets if provided
        results = {'test': test_results}
        
        if X_train is not None and y_train is not None:
            train_results = self.evaluate_model(model, X_train, y_train, model_name, "train")
            results['train'] = train_results
        
        if X_val is not None and y_val is not None:
            val_results = self.evaluate_model(model, X_val, y_val, model_name, "val")
            results['val'] = val_results
        
        # Add optimal threshold
        results['optimal_threshold'] = float(optimal_threshold)
        
        # Save results
        self._save_results(results, model_name)
        
        # Print summary
        self._print_summary(test_results, model_name)
        
        logger.info(f"Evaluation pipeline completed for {model_name}!")
        logger.info(f"Evaluation artifacts saved to: {self.artifact_path}")
        
        return results
    
    def _save_results(self, results: Dict[str, Any], model_name: str) -> None:
        """Save evaluation results to files."""
        # Save metrics JSON
        metrics_data = {
            'model_name': model_name,
            'evaluation_time': str(datetime.now()),
            'optimal_threshold': results.get('optimal_threshold', 0.5)
        }
        
        for dataset in ['train', 'val', 'test']:
            if dataset in results:
                metrics_data[f'{dataset}_metrics'] = results[dataset]['metrics']
        
        with open(self.artifact_path / 'evaluation_metrics.json', 'w') as f:
            json.dump(metrics_data, f, indent=2)
        
        # Save classification report
        if 'test' in results:
            with open(self.artifact_path / 'classification_report.txt', 'w') as f:
                f.write(f"Classification Report for {model_name}\n")
                f.write("=" * 60 + "\n\n")
                f.write(results['test']['classification_report'])
        
        # Save metadata
        metadata = {
            'model_name': model_name,
            'evaluation_time': str(datetime.now()),
            'test_metrics': results['test']['metrics'] if 'test' in results else {}
        }
        save_artifact_metadata(self.artifact_path, metadata)
        
        logger.info(f"Evaluation results saved to: {self.artifact_path}")
    
    def _print_summary(self, results: Dict[str, Any], model_name: str) -> None:
        """Print evaluation summary."""
        metrics = results['metrics']
        
        print(f"\n{'='*60}")
        print(f"EVALUATION SUMMARY - {model_name}")
        print('='*60)
        print(f"\n📊 Test Set Metrics:")
        print(f"   Accuracy:     {metrics['accuracy']:.4f}")
        print(f"   Precision:    {metrics['precision']:.4f}")
        print(f"   Recall:       {metrics['recall']:.4f}")
        print(f"   F1 Score:     {metrics['f1_score']:.4f}")
        print(f"   ROC-AUC:      {metrics['roc_auc']:.4f}")
        print(f"   MCC:          {metrics['mcc']:.4f}")
        print(f"\n📈 Classification Report:")
        print(results['classification_report'])
        print('='*60)


if __name__ == "__main__":
    setup_logging("model_evaluation")
    
    # Load processed data and model
    config = load_config()
    processed_dir = PROJECT_ROOT / config['paths']['processed_data']
    models_dir = PROJECT_ROOT / config['paths']['models_dir']
    
    X_test = np.load(processed_dir / "X_test.npy")
    y_test = np.load(processed_dir / "y_test.npy")
    
    # Load best model
    model = joblib.load(models_dir / "best_model.joblib")
    
    # Run evaluation
    evaluator = ModelEvaluator()
    results = evaluator.run(model, X_test, y_test, model_name="best_model")
