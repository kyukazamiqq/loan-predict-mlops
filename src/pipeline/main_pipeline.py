"""
Main MLOps Pipeline
Orchestrates the complete MLOps workflow from data ingestion to deployment.
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime
import json
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.utils.config import load_config, PROJECT_ROOT, setup_logging, create_directories
from src.data.ingestion import DataIngestion
from src.data.analysis import DataAnalysis
from src.data.preprocessing import DataPreprocessor
from src.models.trainer import ModelTrainer
from src.models.tuning import ModelTuner
from src.evaluation.evaluator import ModelEvaluator
from src.evaluation.testing import ModelTester
from src.evaluation.drift_detection import DriftDetector

logger = logging.getLogger(__name__)


class MLOpsPipeline:
    """Main MLOps Pipeline orchestrator."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize pipeline with configuration."""
        self.config = load_config(config_path)
        self.results = {}
        self.run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create directories
        create_directories(self.config)
        
    def run_data_ingestion(self) -> Dict[str, Any]:
        """Run data ingestion step."""
        logger.info("=" * 60)
        logger.info("STEP 1: DATA INGESTION")
        logger.info("=" * 60)
        
        ingestion = DataIngestion()
        train_df, val_df, test_df = ingestion.run()
        
        self.results['ingestion'] = {
            'train_shape': train_df.shape,
            'val_shape': val_df.shape,
            'test_shape': test_df.shape
        }
        
        return {'train_df': train_df, 'val_df': val_df, 'test_df': test_df}
    
    def run_data_analysis(self, df) -> Dict[str, Any]:
        """Run data analysis step."""
        logger.info("=" * 60)
        logger.info("STEP 2: DATA ANALYSIS")
        logger.info("=" * 60)
        
        analysis = DataAnalysis()
        report = analysis.run(df)
        
        self.results['analysis'] = {
            'artifact_path': str(analysis.artifact_path),
            'target_distribution': report.get('target_distribution', {})
        }
        
        return report
    
    def run_preprocessing(self, train_df, val_df, test_df) -> Dict[str, Any]:
        """Run data preprocessing step."""
        logger.info("=" * 60)
        logger.info("STEP 3: DATA PREPROCESSING")
        logger.info("=" * 60)
        
        preprocessor = DataPreprocessor()
        result = preprocessor.run(train_df, val_df, test_df)
        
        self.results['preprocessing'] = {
            'n_features': len(result['feature_names']),
            'preprocessor_path': str(result['preprocessor_path'])
        }
        
        return result
    
    def run_model_training(self, X_train, y_train, X_val, y_val, 
                          feature_names) -> Dict[str, Any]:
        """Run model training step."""
        logger.info("=" * 60)
        logger.info("STEP 4: MODEL TRAINING")
        logger.info("=" * 60)
        
        trainer = ModelTrainer()
        result = trainer.run(X_train, y_train, X_val, y_val, feature_names)
        
        self.results['training'] = {
            'best_model': result['best_model_name'],
            'models_trained': list(result['results'].keys()),
            'training_history': {
                k: v['metrics'] for k, v in result['training_history'].items()
            }
        }
        
        return result
    
    def run_model_tuning(self, X_train, y_train, 
                        models: Optional[list] = None) -> Dict[str, Any]:
        """Run model tuning step."""
        logger.info("=" * 60)
        logger.info("STEP 5: MODEL TUNING")
        logger.info("=" * 60)
        
        tuner = ModelTuner()
        result = tuner.run(X_train, y_train, models)
        
        self.results['tuning'] = {
            'best_model': result['best_model_name'],
            'best_params': result['best_params'],
            'models_tuned': list(result['results'].keys())
        }
        
        return result
    
    def run_model_evaluation(self, model, X_test, y_test, model_name,
                            X_train=None, y_train=None, X_val=None, y_val=None,
                            feature_names=None) -> Dict[str, Any]:
        """Run model evaluation step."""
        logger.info("=" * 60)
        logger.info("STEP 6: MODEL EVALUATION")
        logger.info("=" * 60)
        
        evaluator = ModelEvaluator()
        result = evaluator.run(
            model, X_test, y_test, model_name,
            X_train, y_train, X_val, y_val, feature_names
        )
        
        self.results['evaluation'] = {
            'test_metrics': result['test']['metrics'],
            'optimal_threshold': result.get('optimal_threshold', 0.5),
            'artifact_path': str(evaluator.artifact_path)
        }
        
        return result
    
    def run_model_testing(self, X_test=None, y_test=None,
                         feature_names=None) -> Dict[str, Any]:
        """Run model testing step."""
        logger.info("=" * 60)
        logger.info("STEP 7: MODEL TESTING")
        logger.info("=" * 60)
        
        tester = ModelTester()
        result = tester.run(X_test=X_test, y_test=y_test, 
                           feature_names=feature_names)
        
        self.results['testing'] = {
            'test_metrics': result['main_test']['metrics'],
            'edge_cases_passed': result['edge_cases']['prediction_consistent'],
            'performance': result['performance'],
            'artifact_path': str(tester.artifact_path)
        }
        
        return result
    
    def run_drift_detection(self, reference_data=None, 
                           current_data=None) -> Dict[str, Any]:
        """Run drift detection step."""
        logger.info("=" * 60)
        logger.info("STEP 8: DRIFT DETECTION")
        logger.info("=" * 60)
        
        detector = DriftDetector()
        result = detector.run(reference_data, current_data)
        
        data_drift = result.get('data_drift', {})
        self.results['drift_detection'] = {
            'drift_detected': data_drift.get('dataset_drift_detected', False),
            'drift_share': data_drift.get('drift_share', 0),
            'drifted_columns': len(data_drift.get('drifted_columns', [])),
            'artifact_path': str(detector.artifact_path)
        }
        
        return result
    
    def save_pipeline_results(self) -> None:
        """Save complete pipeline results."""
        reports_dir = PROJECT_ROOT / self.config['paths'].get('reports_dir', 'artifacts/reports')
        reports_dir.mkdir(parents=True, exist_ok=True)
        
        results_file = reports_dir / f"pipeline_results_{self.run_timestamp}.json"
        
        # Add metadata
        self.results['metadata'] = {
            'run_timestamp': self.run_timestamp,
            'config_used': {
                'project_name': self.config['project']['name'],
                'project_version': self.config['project']['version']
            }
        }
        
        with open(results_file, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        
        logger.info(f"Pipeline results saved to: {results_file}")
    
    def print_summary(self) -> None:
        """Print pipeline execution summary."""
        print("\n" + "=" * 70)
        print("MLOPS PIPELINE EXECUTION SUMMARY")
        print("=" * 70)
        
        print(f"\n📅 Run Timestamp: {self.run_timestamp}")
        
        # Data Summary
        if 'ingestion' in self.results:
            print(f"\n📊 Data:")
            print(f"   Train: {self.results['ingestion']['train_shape']}")
            print(f"   Val:   {self.results['ingestion']['val_shape']}")
            print(f"   Test:  {self.results['ingestion']['test_shape']}")
        
        # Preprocessing Summary
        if 'preprocessing' in self.results:
            print(f"\n🔧 Preprocessing:")
            print(f"   Features: {self.results['preprocessing']['n_features']}")
        
        # Training Summary
        if 'training' in self.results:
            print(f"\n🎯 Training:")
            print(f"   Models trained: {', '.join(self.results['training']['models_trained'])}")
            print(f"   Best model: {self.results['training']['best_model']}")
        
        # Tuning Summary
        if 'tuning' in self.results:
            print(f"\n⚙️ Tuning:")
            print(f"   Best tuned model: {self.results['tuning']['best_model']}")
        
        # Evaluation Summary
        if 'evaluation' in self.results:
            metrics = self.results['evaluation']['test_metrics']
            print(f"\n📈 Evaluation (Test Set):")
            print(f"   Accuracy:  {metrics['accuracy']:.4f}")
            print(f"   Precision: {metrics['precision']:.4f}")
            print(f"   Recall:    {metrics['recall']:.4f}")
            print(f"   F1 Score:  {metrics['f1_score']:.4f}")
            print(f"   ROC-AUC:   {metrics['roc_auc']:.4f}")
        
        # Testing Summary
        if 'testing' in self.results:
            perf = self.results['testing']['performance']
            print(f"\n⚡ Performance:")
            print(f"   Single prediction: {perf['single_prediction_time_ms']:.2f} ms")
            print(f"   Throughput: {perf['throughput_samples_per_sec']:.0f} samples/sec")
        
        # Drift Summary
        if 'drift_detection' in self.results:
            drift = self.results['drift_detection']
            print(f"\n🔍 Drift Detection:")
            print(f"   Drift detected: {drift['drift_detected']}")
            print(f"   Drift share: {drift['drift_share']:.2%}")
        
        print("\n" + "=" * 70)
        print("Pipeline execution completed successfully!")
        print("=" * 70 + "\n")
    
    def run_full_pipeline(self, skip_tuning: bool = False,
                         skip_drift: bool = False) -> Dict[str, Any]:
        """
        Run the complete MLOps pipeline.
        
        Args:
            skip_tuning: Skip hyperparameter tuning step
            skip_drift: Skip drift detection step
            
        Returns:
            Dictionary with all pipeline results
        """
        logger.info("Starting Full MLOps Pipeline...")
        logger.info(f"Run timestamp: {self.run_timestamp}")
        
        try:
            # Step 1: Data Ingestion
            data = self.run_data_ingestion()
            train_df = data['train_df']
            val_df = data['val_df']
            test_df = data['test_df']
            
            # Step 2: Data Analysis
            self.run_data_analysis(train_df)
            
            # Step 3: Preprocessing
            prep_result = self.run_preprocessing(train_df, val_df, test_df)
            X_train = prep_result['X_train']
            y_train = prep_result['y_train']
            X_val = prep_result['X_val']
            y_val = prep_result['y_val']
            X_test = prep_result['X_test']
            y_test = prep_result['y_test']
            feature_names = prep_result['feature_names']
            
            # Step 4: Model Training
            training_result = self.run_model_training(
                X_train, y_train, X_val, y_val, feature_names
            )
            best_model = training_result['best_model']
            best_model_name = training_result['best_model_name']
            
            # Step 5: Model Tuning (optional)
            if not skip_tuning:
                tuning_result = self.run_model_tuning(X_train, y_train)
                # Use tuned model if available
                if tuning_result['best_model'] is not None:
                    best_model = tuning_result['best_model']
                    best_model_name = f"{tuning_result['best_model_name']}_tuned"
            
            # Step 6: Model Evaluation
            self.run_model_evaluation(
                best_model, X_test, y_test, best_model_name,
                X_train, y_train, X_val, y_val, feature_names
            )
            
            # Step 7: Model Testing
            self.run_model_testing(X_test, y_test, feature_names)
            
            # Step 8: Drift Detection (optional)
            if not skip_drift:
                # Load raw data for drift detection
                from src.data.ingestion import DataIngestion
                ingestion = DataIngestion()
                raw_df = ingestion.load_data()
                
                # Split for drift detection
                split_idx = int(len(raw_df) * 0.5)
                reference_data = raw_df.iloc[:split_idx]
                current_data = raw_df.iloc[split_idx:]
                
                self.run_drift_detection(reference_data, current_data)
            
            # Save results
            self.save_pipeline_results()
            
            # Print summary
            self.print_summary()
            
            logger.info("Full MLOps Pipeline completed successfully!")
            
            return self.results
            
        except Exception as e:
            logger.error(f"Pipeline execution failed: {e}")
            raise
    
    def run_training_only(self) -> Dict[str, Any]:
        """Run only the training pipeline (without tuning)."""
        logger.info("Starting Training Pipeline...")
        
        # Data Ingestion
        data = self.run_data_ingestion()
        train_df = data['train_df']
        val_df = data['val_df']
        test_df = data['test_df']
        
        # Analysis
        self.run_data_analysis(train_df)
        
        # Preprocessing
        prep_result = self.run_preprocessing(train_df, val_df, test_df)
        
        # Training
        training_result = self.run_model_training(
            prep_result['X_train'], prep_result['y_train'],
            prep_result['X_val'], prep_result['y_val'],
            prep_result['feature_names']
        )
        
        # Evaluation
        self.run_model_evaluation(
            training_result['best_model'],
            prep_result['X_test'], prep_result['y_test'],
            training_result['best_model_name'],
            prep_result['X_train'], prep_result['y_train'],
            prep_result['X_val'], prep_result['y_val'],
            prep_result['feature_names']
        )
        
        # Save and print
        self.save_pipeline_results()
        self.print_summary()
        
        return self.results


def main():
    """Main entry point for the pipeline."""
    parser = argparse.ArgumentParser(description='MLOps Pipeline')
    parser.add_argument('--mode', type=str, default='full',
                       choices=['full', 'training', 'evaluation', 'drift'],
                       help='Pipeline mode to run')
    parser.add_argument('--skip-tuning', action='store_true',
                       help='Skip hyperparameter tuning')
    parser.add_argument('--skip-drift', action='store_true',
                       help='Skip drift detection')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to config file')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging("pipeline")
    
    # Initialize pipeline
    pipeline = MLOpsPipeline(args.config)
    
    # Run based on mode
    if args.mode == 'full':
        pipeline.run_full_pipeline(
            skip_tuning=args.skip_tuning,
            skip_drift=args.skip_drift
        )
    elif args.mode == 'training':
        pipeline.run_training_only()
    elif args.mode == 'evaluation':
        # Load existing model and run evaluation
        from src.evaluation.evaluator import ModelEvaluator
        import numpy as np
        import joblib
        
        processed_dir = PROJECT_ROOT / pipeline.config['paths']['processed_data']
        models_dir = PROJECT_ROOT / pipeline.config['paths']['models_dir']
        
        X_test = np.load(processed_dir / "X_test.npy")
        y_test = np.load(processed_dir / "y_test.npy")
        model = joblib.load(models_dir / "best_model.joblib")
        
        evaluator = ModelEvaluator()
        evaluator.run(model, X_test, y_test, "best_model")
        
    elif args.mode == 'drift':
        pipeline.run_drift_detection()


if __name__ == "__main__":
    main()
