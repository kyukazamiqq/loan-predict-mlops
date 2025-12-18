"""
Drift Detection Module using Evidently
Monitors data drift and model performance drift.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List
import logging
import json
from datetime import datetime

from evidently import ColumnMapping
from evidently.report import Report
from evidently.metrics import (
    DataDriftTable,
    DatasetDriftMetric,
    ColumnDriftMetric,
    DatasetMissingValuesMetric,
    DatasetSummaryMetric
)
from evidently.metric_preset import DataDriftPreset, DataQualityPreset, TargetDriftPreset
from evidently.test_suite import TestSuite
from evidently.tests import (
    TestNumberOfColumnsWithMissingValues,
    TestNumberOfRowsWithMissingValues,
    TestNumberOfDuplicatedRows,
    TestNumberOfDuplicatedColumns,
    TestColumnsType,
    TestNumberOfDriftedColumns,
    TestShareOfDriftedColumns
)

from src.utils.config import load_config, PROJECT_ROOT, setup_logging, get_artifact_path, save_artifact_metadata

logger = logging.getLogger(__name__)


class DriftDetector:
    """Class for detecting data and model drift using Evidently."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize DriftDetector with configuration."""
        self.config = load_config(config_path)
        self.drift_config = self.config.get('drift', {})
        self.data_config = self.config.get('data', {})
        self.paths_config = self.config.get('paths', {})
        
        self.column_mapping = None
        self.artifact_path = None
        self.drift_results = {}
    
    def _setup_column_mapping(self, df: pd.DataFrame) -> ColumnMapping:
        """
        Setup column mapping for Evidently.
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            ColumnMapping object
        """
        target_col = self.data_config.get('target_column', 'loan_status')
        numerical_cols = self.data_config.get('numerical_columns', [])
        categorical_cols = self.data_config.get('categorical_columns', [])
        id_col = self.data_config.get('id_column', 'customer_id')
        
        # Filter to existing columns
        existing_numerical = [col for col in numerical_cols if col in df.columns]
        existing_categorical = [col for col in categorical_cols if col in df.columns]
        
        column_mapping = ColumnMapping(
            target=target_col if target_col in df.columns else None,
            numerical_features=existing_numerical if existing_numerical else None,
            categorical_features=existing_categorical if existing_categorical else None,
            id=id_col if id_col in df.columns else None
        )
        
        return column_mapping
    
    def generate_data_drift_report(self, reference_data: pd.DataFrame,
                                   current_data: pd.DataFrame,
                                   save_path: Optional[Path] = None) -> Dict[str, Any]:
        """
        Generate data drift report.
        
        Args:
            reference_data: Reference (training) data
            current_data: Current (production) data
            save_path: Path to save the report
            
        Returns:
            Dictionary with drift metrics
        """
        logger.info("Generating data drift report...")
        
        # Setup column mapping
        column_mapping = self._setup_column_mapping(reference_data)
        
        # Create report
        report = Report(metrics=[
            DatasetDriftMetric(),
            DataDriftTable(),
            DatasetSummaryMetric(),
            DatasetMissingValuesMetric()
        ])
        
        report.run(
            reference_data=reference_data,
            current_data=current_data,
            column_mapping=column_mapping
        )
        
        # Save HTML report
        if save_path:
            html_path = save_path / "data_drift_report.html"
            report.save_html(str(html_path))
            logger.info(f"Data drift report saved to: {html_path}")
        
        # Get metrics as dictionary
        report_dict = report.as_dict()
        
        # Extract key drift metrics
        drift_metrics = self._extract_drift_metrics(report_dict)
        
        return drift_metrics
    
    def generate_data_quality_report(self, reference_data: pd.DataFrame,
                                    current_data: pd.DataFrame,
                                    save_path: Optional[Path] = None) -> Dict[str, Any]:
        """
        Generate data quality report.
        
        Args:
            reference_data: Reference data
            current_data: Current data
            save_path: Path to save the report
            
        Returns:
            Dictionary with quality metrics
        """
        logger.info("Generating data quality report...")
        
        column_mapping = self._setup_column_mapping(reference_data)
        
        report = Report(metrics=[
            DataQualityPreset()
        ])
        
        report.run(
            reference_data=reference_data,
            current_data=current_data,
            column_mapping=column_mapping
        )
        
        if save_path:
            html_path = save_path / "data_quality_report.html"
            report.save_html(str(html_path))
            logger.info(f"Data quality report saved to: {html_path}")
        
        return report.as_dict()
    
    def generate_target_drift_report(self, reference_data: pd.DataFrame,
                                    current_data: pd.DataFrame,
                                    save_path: Optional[Path] = None) -> Dict[str, Any]:
        """
        Generate target drift report.
        
        Args:
            reference_data: Reference data
            current_data: Current data
            save_path: Path to save the report
            
        Returns:
            Dictionary with target drift metrics
        """
        logger.info("Generating target drift report...")
        
        column_mapping = self._setup_column_mapping(reference_data)
        
        if column_mapping.target is None:
            logger.warning("No target column found. Skipping target drift report.")
            return {}
        
        report = Report(metrics=[
            TargetDriftPreset()
        ])
        
        report.run(
            reference_data=reference_data,
            current_data=current_data,
            column_mapping=column_mapping
        )
        
        if save_path:
            html_path = save_path / "target_drift_report.html"
            report.save_html(str(html_path))
            logger.info(f"Target drift report saved to: {html_path}")
        
        return report.as_dict()
    
    def run_drift_tests(self, reference_data: pd.DataFrame,
                       current_data: pd.DataFrame,
                       save_path: Optional[Path] = None) -> Dict[str, Any]:
        """
        Run drift test suite.
        
        Args:
            reference_data: Reference data
            current_data: Current data
            save_path: Path to save the report
            
        Returns:
            Dictionary with test results
        """
        logger.info("Running drift test suite...")
        
        column_mapping = self._setup_column_mapping(reference_data)
        
        test_suite = TestSuite(tests=[
            TestNumberOfColumnsWithMissingValues(),
            TestNumberOfRowsWithMissingValues(),
            TestNumberOfDuplicatedRows(),
            TestNumberOfDriftedColumns(),
            TestShareOfDriftedColumns()
        ])
        
        test_suite.run(
            reference_data=reference_data,
            current_data=current_data,
            column_mapping=column_mapping
        )
        
        if save_path:
            html_path = save_path / "drift_tests_report.html"
            test_suite.save_html(str(html_path))
            logger.info(f"Drift tests report saved to: {html_path}")
        
        return test_suite.as_dict()
    
    def _extract_drift_metrics(self, report_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract key drift metrics from report dictionary.
        
        Args:
            report_dict: Full report dictionary
            
        Returns:
            Dictionary with key drift metrics
        """
        metrics = {
            'dataset_drift_detected': False,
            'drift_share': 0.0,
            'drifted_columns': [],
            'n_drifted_columns': 0,
            'n_total_columns': 0
        }
        
        try:
            for metric in report_dict.get('metrics', []):
                result = metric.get('result', {})
                
                if 'dataset_drift' in result:
                    metrics['dataset_drift_detected'] = result['dataset_drift']
                    
                if 'drift_share' in result:
                    metrics['drift_share'] = result['drift_share']
                    
                if 'number_of_drifted_columns' in result:
                    metrics['n_drifted_columns'] = result['number_of_drifted_columns']
                    
                if 'number_of_columns' in result:
                    metrics['n_total_columns'] = result['number_of_columns']
                    
                if 'drift_by_columns' in result:
                    for col, col_result in result['drift_by_columns'].items():
                        if col_result.get('drift_detected', False):
                            metrics['drifted_columns'].append({
                                'column': col,
                                'drift_score': col_result.get('drift_score', 0),
                                'stattest_name': col_result.get('stattest_name', '')
                            })
        except Exception as e:
            logger.warning(f"Error extracting drift metrics: {e}")
        
        return metrics
    
    def check_feature_drift(self, reference_data: pd.DataFrame,
                           current_data: pd.DataFrame,
                           feature_name: str) -> Dict[str, Any]:
        """
        Check drift for a specific feature.
        
        Args:
            reference_data: Reference data
            current_data: Current data
            feature_name: Name of the feature to check
            
        Returns:
            Dictionary with feature drift results
        """
        logger.info(f"Checking drift for feature: {feature_name}")
        
        if feature_name not in reference_data.columns or feature_name not in current_data.columns:
            return {'error': f"Feature '{feature_name}' not found in data"}
        
        report = Report(metrics=[
            ColumnDriftMetric(column_name=feature_name)
        ])
        
        report.run(
            reference_data=reference_data,
            current_data=current_data
        )
        
        report_dict = report.as_dict()
        
        # Extract results
        result = {}
        for metric in report_dict.get('metrics', []):
            if 'column_name' in metric.get('result', {}):
                result = metric['result']
                break
        
        return result
    
    def generate_comprehensive_report(self, reference_data: pd.DataFrame,
                                     current_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate comprehensive drift analysis report.
        
        Args:
            reference_data: Reference data
            current_data: Current data
            
        Returns:
            Dictionary with all drift analysis results
        """
        logger.info("Generating comprehensive drift report...")
        
        # Create artifact directory
        self.artifact_path = get_artifact_path("drift", "detection")
        reports_dir = self.artifact_path / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        
        results = {
            'analysis_time': str(datetime.now()),
            'reference_data_shape': reference_data.shape,
            'current_data_shape': current_data.shape
        }
        
        # Data drift report
        try:
            results['data_drift'] = self.generate_data_drift_report(
                reference_data, current_data, reports_dir
            )
        except Exception as e:
            logger.error(f"Error generating data drift report: {e}")
            results['data_drift'] = {'error': str(e)}
        
        # Data quality report
        try:
            results['data_quality'] = self.generate_data_quality_report(
                reference_data, current_data, reports_dir
            )
        except Exception as e:
            logger.error(f"Error generating data quality report: {e}")
            results['data_quality'] = {'error': str(e)}
        
        # Target drift report
        try:
            results['target_drift'] = self.generate_target_drift_report(
                reference_data, current_data, reports_dir
            )
        except Exception as e:
            logger.error(f"Error generating target drift report: {e}")
            results['target_drift'] = {'error': str(e)}
        
        # Drift tests
        try:
            results['drift_tests'] = self.run_drift_tests(
                reference_data, current_data, reports_dir
            )
        except Exception as e:
            logger.error(f"Error running drift tests: {e}")
            results['drift_tests'] = {'error': str(e)}
        
        # Save summary
        self._save_summary(results)
        
        return results
    
    def _save_summary(self, results: Dict[str, Any]) -> None:
        """Save drift analysis summary."""
        # Create summary
        summary = {
            'analysis_time': results['analysis_time'],
            'reference_data_shape': list(results['reference_data_shape']),
            'current_data_shape': list(results['current_data_shape']),
            'data_drift_detected': results.get('data_drift', {}).get('dataset_drift_detected', False),
            'drift_share': results.get('data_drift', {}).get('drift_share', 0),
            'drifted_columns': results.get('data_drift', {}).get('drifted_columns', [])
        }
        
        # Save as JSON
        with open(self.artifact_path / 'drift_summary.json', 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        
        # Save metadata
        save_artifact_metadata(self.artifact_path, summary)
        
        logger.info(f"Drift summary saved to: {self.artifact_path}")
    
    def run(self, reference_data: Optional[pd.DataFrame] = None,
           current_data: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """
        Run complete drift detection pipeline.
        
        Args:
            reference_data: Reference data (training data)
            current_data: Current data (production data)
            
        Returns:
            Dictionary with drift detection results
        """
        logger.info("Starting drift detection pipeline...")
        
        # Load data if not provided
        if reference_data is None or current_data is None:
            reference_data, current_data = self._load_default_data()
        
        # Generate comprehensive report
        results = self.generate_comprehensive_report(reference_data, current_data)
        
        # Print summary
        self._print_summary(results)
        
        logger.info(f"Drift detection completed!")
        logger.info(f"Drift artifacts saved to: {self.artifact_path}")
        
        return results
    
    def _load_default_data(self):
        """Load default reference and current data."""
        processed_dir = PROJECT_ROOT / self.paths_config.get('processed_data', 'data/processed')
        raw_data_path = PROJECT_ROOT / self.paths_config.get('raw_data', 'data/production_data.csv')
        
        # Load full data
        df = pd.read_csv(raw_data_path)
        
        # Split into reference and current
        ratio = self.drift_config.get('reference_data_ratio', 0.5)
        split_idx = int(len(df) * ratio)
        
        reference_data = df.iloc[:split_idx]
        current_data = df.iloc[split_idx:]
        
        logger.info(f"Reference data: {reference_data.shape}, Current data: {current_data.shape}")
        
        return reference_data, current_data
    
    def _print_summary(self, results: Dict[str, Any]) -> None:
        """Print drift detection summary."""
        data_drift = results.get('data_drift', {})
        
        print(f"\n{'='*60}")
        print("DRIFT DETECTION SUMMARY")
        print('='*60)
        print(f"\n📊 Data Overview:")
        print(f"   Reference data shape: {results['reference_data_shape']}")
        print(f"   Current data shape:   {results['current_data_shape']}")
        
        print(f"\n🔍 Drift Analysis:")
        print(f"   Dataset drift detected: {data_drift.get('dataset_drift_detected', 'N/A')}")
        print(f"   Drift share:            {data_drift.get('drift_share', 0):.2%}")
        print(f"   Drifted columns:        {data_drift.get('n_drifted_columns', 0)}/{data_drift.get('n_total_columns', 0)}")
        
        drifted_cols = data_drift.get('drifted_columns', [])
        if drifted_cols:
            print(f"\n⚠️ Drifted Columns:")
            for col_info in drifted_cols[:5]:  # Show top 5
                print(f"   - {col_info['column']}: score={col_info.get('drift_score', 0):.4f}")
        
        print(f"\n📁 Reports saved to: {self.artifact_path}")
        print('='*60)


if __name__ == "__main__":
    setup_logging("drift_detection")
    
    # Run drift detection
    detector = DriftDetector()
    results = detector.run()
