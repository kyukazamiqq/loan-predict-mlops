"""
Model Testing Module
Comprehensive testing of trained models on unseen data.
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
    roc_auc_score, confusion_matrix, classification_report
)

from src.utils.config import load_config, PROJECT_ROOT, setup_logging, get_artifact_path, save_artifact_metadata

logger = logging.getLogger(__name__)


class ModelTester:
    """Class for testing trained models on unseen data."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize ModelTester with configuration."""
        self.config = load_config(config_path)
        self.paths_config = self.config.get('paths', {})
        self.data_config = self.config.get('data', {})
        
        self.test_results = {}
        self.artifact_path = None
    
    def load_model(self, model_path: Optional[Path] = None) -> Any:
        """
        Load trained model from disk.
        
        Args:
            model_path: Path to the model file. If None, loads best model.
            
        Returns:
            Loaded model
        """
        if model_path is None:
            models_dir = PROJECT_ROOT / self.paths_config.get('models_dir', 'artifacts/models')
            model_path = models_dir / "best_model.joblib"
        
        logger.info(f"Loading model from: {model_path}")
        model = joblib.load(model_path)
        
        return model
    
    def load_preprocessor(self, preprocessor_path: Optional[Path] = None):
        """
        Load preprocessor from disk.
        
        Args:
            preprocessor_path: Path to preprocessor directory
            
        Returns:
            Loaded preprocessor
        """
        from src.data.preprocessing import DataPreprocessor
        
        preprocessor = DataPreprocessor()
        
        if preprocessor_path is None:
            # Find the latest preprocessor
            artifacts_dir = PROJECT_ROOT / self.paths_config.get('artifacts_dir', 'artifacts')
            preprocessor_dirs = list(artifacts_dir.glob("preprocessing_*"))
            if preprocessor_dirs:
                preprocessor_path = sorted(preprocessor_dirs)[-1]
        
        if preprocessor_path:
            preprocessor.load(preprocessor_path)
            logger.info(f"Preprocessor loaded from: {preprocessor_path}")
        
        return preprocessor
    
    def test_on_data(self, model: Any, X: np.ndarray, y: np.ndarray,
                    dataset_name: str = "test") -> Dict[str, Any]:
        """
        Test model on given data.
        
        Args:
            model: Trained model
            X: Features
            y: True labels
            dataset_name: Name of the dataset
            
        Returns:
            Dictionary with test results
        """
        logger.info(f"Testing model on {dataset_name} set...")
        
        # Get predictions
        y_pred = model.predict(X)
        y_proba = model.predict_proba(X)[:, 1]
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, zero_division=0),
            'recall': recall_score(y, y_pred, zero_division=0),
            'f1_score': f1_score(y, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y, y_proba),
        }
        
        # Confusion matrix
        cm = confusion_matrix(y, y_pred)
        
        # Classification report
        report = classification_report(y, y_pred, target_names=['Rejected (0)', 'Approved (1)'])
        
        results = {
            'dataset_name': dataset_name,
            'metrics': metrics,
            'confusion_matrix': cm.tolist(),
            'classification_report': report,
            'n_samples': len(y),
            'n_positive': int(y.sum()),
            'n_negative': int(len(y) - y.sum()),
            'predictions': {
                'y_true': y.tolist(),
                'y_pred': y_pred.tolist(),
                'y_proba': y_proba.tolist()
            }
        }
        
        return results
    
    def test_on_new_data(self, model: Any, preprocessor: Any, 
                        data_path: str) -> Dict[str, Any]:
        """
        Test model on new unseen data.
        
        Args:
            model: Trained model
            preprocessor: Fitted preprocessor
            data_path: Path to new data CSV
            
        Returns:
            Dictionary with test results
        """
        logger.info(f"Testing model on new data from: {data_path}")
        
        # Load data
        df = pd.read_csv(data_path)
        
        # Check if target column exists
        target_col = self.data_config.get('target_column', 'loan_status')
        has_target = target_col in df.columns
        
        # Transform data
        X, y = preprocessor.transform(df)
        
        if has_target and y is not None:
            results = self.test_on_data(model, X, y, "new_data")
        else:
            # Only predictions, no metrics
            y_pred = model.predict(X)
            y_proba = model.predict_proba(X)[:, 1]
            
            results = {
                'dataset_name': 'new_data',
                'n_samples': len(X),
                'predictions': {
                    'y_pred': y_pred.tolist(),
                    'y_proba': y_proba.tolist()
                },
                'metrics': None
            }
        
        return results
    
    def test_edge_cases(self, model: Any, X: np.ndarray, 
                       feature_names: List[str]) -> Dict[str, Any]:
        """
        Test model on edge cases.
        
        Args:
            model: Trained model
            X: Features
            feature_names: List of feature names
            
        Returns:
            Dictionary with edge case test results
        """
        logger.info("Testing edge cases...")
        
        results = {}
        
        # Test 1: Predictions on minimum values
        X_min = np.min(X, axis=0).reshape(1, -1)
        pred_min = model.predict_proba(X_min)[0, 1]
        results['min_values_prob'] = float(pred_min)
        
        # Test 2: Predictions on maximum values
        X_max = np.max(X, axis=0).reshape(1, -1)
        pred_max = model.predict_proba(X_max)[0, 1]
        results['max_values_prob'] = float(pred_max)
        
        # Test 3: Predictions on mean values
        X_mean = np.mean(X, axis=0).reshape(1, -1)
        pred_mean = model.predict_proba(X_mean)[0, 1]
        results['mean_values_prob'] = float(pred_mean)
        
        # Test 4: Prediction consistency (same input = same output)
        X_sample = X[0:1]
        predictions = [model.predict(X_sample)[0] for _ in range(10)]
        results['prediction_consistent'] = len(set(predictions)) == 1
        
        # Test 5: Check probability bounds
        y_proba = model.predict_proba(X)[:, 1]
        results['prob_in_bounds'] = bool((y_proba >= 0).all() and (y_proba <= 1).all())
        
        # Test 6: Check prediction distribution
        y_pred = model.predict(X)
        results['prediction_distribution'] = {
            'class_0_count': int((y_pred == 0).sum()),
            'class_1_count': int((y_pred == 1).sum()),
            'class_0_ratio': float((y_pred == 0).mean()),
            'class_1_ratio': float((y_pred == 1).mean())
        }
        
        logger.info(f"Edge case tests completed: {results}")
        
        return results
    
    def test_performance_metrics(self, model: Any, X: np.ndarray) -> Dict[str, Any]:
        """
        Test model performance (inference time, etc.).
        
        Args:
            model: Trained model
            X: Features
            
        Returns:
            Dictionary with performance metrics
        """
        import time
        
        logger.info("Testing model performance...")
        
        # Single prediction time
        X_single = X[0:1]
        start_time = time.time()
        for _ in range(100):
            model.predict(X_single)
        single_pred_time = (time.time() - start_time) / 100
        
        # Batch prediction time
        start_time = time.time()
        model.predict(X)
        batch_pred_time = time.time() - start_time
        
        # Throughput
        throughput = len(X) / batch_pred_time
        
        results = {
            'single_prediction_time_ms': single_pred_time * 1000,
            'batch_prediction_time_s': batch_pred_time,
            'batch_size': len(X),
            'throughput_samples_per_sec': throughput
        }
        
        logger.info(f"Performance metrics: {results}")
        
        return results
    
    def plot_test_results(self, results: Dict[str, Any], save_path: Path) -> None:
        """
        Plot test results visualization.
        
        Args:
            results: Test results dictionary
            save_path: Path to save plots
        """
        if results.get('metrics') is None:
            return
        
        # Confusion Matrix
        cm = np.array(results['confusion_matrix'])
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Confusion matrix heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                   xticklabels=['Rejected (0)', 'Approved (1)'],
                   yticklabels=['Rejected (0)', 'Approved (1)'])
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('Actual')
        axes[0].set_title(f"Test Set - Confusion Matrix")
        
        # Metrics bar plot
        metrics = results['metrics']
        metric_names = list(metrics.keys())
        metric_values = list(metrics.values())
        
        bars = axes[1].bar(metric_names, metric_values, color='steelblue', edgecolor='black')
        axes[1].set_ylabel('Score')
        axes[1].set_title('Test Set - Metrics')
        axes[1].set_ylim([0, 1.1])
        
        for bar, value in zip(bars, metric_values):
            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{value:.4f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(save_path / 'test_results.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # Prediction distribution
        if 'predictions' in results:
            y_proba = np.array(results['predictions']['y_proba'])
            y_true = np.array(results['predictions']['y_true'])
            
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # Probability distribution by class
            axes[0].hist(y_proba[y_true == 0], bins=50, alpha=0.5, label='Rejected (0)', color='red')
            axes[0].hist(y_proba[y_true == 1], bins=50, alpha=0.5, label='Approved (1)', color='green')
            axes[0].set_xlabel('Predicted Probability')
            axes[0].set_ylabel('Count')
            axes[0].set_title('Probability Distribution by True Class')
            axes[0].legend()
            
            # Overall probability distribution
            axes[1].hist(y_proba, bins=50, edgecolor='black', alpha=0.7)
            axes[1].axvline(x=0.5, color='red', linestyle='--', label='Threshold (0.5)')
            axes[1].set_xlabel('Predicted Probability')
            axes[1].set_ylabel('Count')
            axes[1].set_title('Overall Probability Distribution')
            axes[1].legend()
            
            plt.tight_layout()
            plt.savefig(save_path / 'test_probability_distribution.png', dpi=150, bbox_inches='tight')
            plt.close()
    
    def run(self, model_path: Optional[Path] = None,
           X_test: Optional[np.ndarray] = None,
           y_test: Optional[np.ndarray] = None,
           feature_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Run complete testing pipeline.
        
        Args:
            model_path: Path to model file
            X_test: Test features
            y_test: Test labels
            feature_names: List of feature names
            
        Returns:
            Dictionary with all test results
        """
        logger.info("Starting model testing pipeline...")
        
        # Create artifact directory
        self.artifact_path = get_artifact_path("model", "testing")
        plots_dir = self.artifact_path / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        # Load model
        model = self.load_model(model_path)
        
        # Load test data if not provided
        if X_test is None or y_test is None:
            processed_dir = PROJECT_ROOT / self.paths_config.get('processed_data', 'data/processed')
            X_test = np.load(processed_dir / "X_test.npy")
            y_test = np.load(processed_dir / "y_test.npy")
        
        # Run tests
        results = {}
        
        # Main test
        logger.info("Running main test...")
        results['main_test'] = self.test_on_data(model, X_test, y_test, "test")
        
        # Edge cases test
        logger.info("Running edge case tests...")
        results['edge_cases'] = self.test_edge_cases(model, X_test, feature_names or [])
        
        # Performance test
        logger.info("Running performance tests...")
        results['performance'] = self.test_performance_metrics(model, X_test)
        
        # Generate plots
        logger.info("Generating test result plots...")
        self.plot_test_results(results['main_test'], plots_dir)
        
        # Save results
        self._save_results(results)
        
        # Print summary
        self._print_summary(results)
        
        logger.info(f"Model testing completed!")
        logger.info(f"Test artifacts saved to: {self.artifact_path}")
        
        return results
    
    def _save_results(self, results: Dict[str, Any]) -> None:
        """Save test results to files."""
        # Save main results (excluding large arrays)
        results_to_save = {
            'testing_time': str(datetime.now()),
            'main_test': {
                k: v for k, v in results['main_test'].items() 
                if k != 'predictions'
            },
            'edge_cases': results['edge_cases'],
            'performance': results['performance']
        }
        
        with open(self.artifact_path / 'test_results.json', 'w') as f:
            json.dump(results_to_save, f, indent=2)
        
        # Save classification report
        with open(self.artifact_path / 'test_classification_report.txt', 'w') as f:
            f.write("Model Testing - Classification Report\n")
            f.write("=" * 60 + "\n\n")
            f.write(results['main_test']['classification_report'])
        
        # Save metadata
        metadata = {
            'testing_time': str(datetime.now()),
            'test_accuracy': results['main_test']['metrics']['accuracy'],
            'test_roc_auc': results['main_test']['metrics']['roc_auc'],
            'n_test_samples': results['main_test']['n_samples']
        }
        save_artifact_metadata(self.artifact_path, metadata)
    
    def _print_summary(self, results: Dict[str, Any]) -> None:
        """Print testing summary."""
        main_test = results['main_test']
        metrics = main_test['metrics']
        performance = results['performance']
        edge_cases = results['edge_cases']
        
        print(f"\n{'='*60}")
        print("MODEL TESTING SUMMARY")
        print('='*60)
        print(f"\n📊 Test Set Results (n={main_test['n_samples']}):")
        print(f"   Accuracy:     {metrics['accuracy']:.4f}")
        print(f"   Precision:    {metrics['precision']:.4f}")
        print(f"   Recall:       {metrics['recall']:.4f}")
        print(f"   F1 Score:     {metrics['f1_score']:.4f}")
        print(f"   ROC-AUC:      {metrics['roc_auc']:.4f}")
        
        print(f"\n⚡ Performance:")
        print(f"   Single prediction: {performance['single_prediction_time_ms']:.2f} ms")
        print(f"   Batch prediction:  {performance['batch_prediction_time_s']:.2f} s")
        print(f"   Throughput:        {performance['throughput_samples_per_sec']:.0f} samples/sec")
        
        print(f"\n🔍 Edge Case Tests:")
        print(f"   Predictions consistent: {edge_cases['prediction_consistent']}")
        print(f"   Probabilities in bounds: {edge_cases['prob_in_bounds']}")
        
        print(f"\n📈 Prediction Distribution:")
        dist = edge_cases['prediction_distribution']
        print(f"   Class 0 (Rejected): {dist['class_0_count']} ({dist['class_0_ratio']:.2%})")
        print(f"   Class 1 (Approved): {dist['class_1_count']} ({dist['class_1_ratio']:.2%})")
        print('='*60)


if __name__ == "__main__":
    setup_logging("model_testing")
    
    # Run testing pipeline
    tester = ModelTester()
    results = tester.run()
