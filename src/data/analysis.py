"""
Data Analysis Module
Performs exploratory data analysis and generates reports.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, Any, Optional, List
import logging
import json

from src.utils.config import load_config, PROJECT_ROOT, setup_logging, get_artifact_path

logger = logging.getLogger(__name__)


class DataAnalysis:
    """Class for exploratory data analysis."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize DataAnalysis with configuration."""
        self.config = load_config(config_path)
        self.data_config = self.config.get('data', {})
        self.paths_config = self.config.get('paths', {})
        self.artifact_path = None
        
    def get_basic_stats(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get basic statistics of the dataset.
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            Dictionary with basic statistics
        """
        stats = {
            'shape': df.shape,
            'columns': list(df.columns),
            'dtypes': df.dtypes.astype(str).to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'missing_percentage': (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
            'duplicates': int(df.duplicated().sum()),
            'memory_usage_mb': round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2)
        }
        
        return stats
    
    def get_numerical_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Get statistics for numerical columns.
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            DataFrame with numerical statistics
        """
        numerical_cols = self.data_config.get('numerical_columns', [])
        existing_cols = [col for col in numerical_cols if col in df.columns]
        
        if not existing_cols:
            existing_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        stats = df[existing_cols].describe().T
        stats['skewness'] = df[existing_cols].skew()
        stats['kurtosis'] = df[existing_cols].kurtosis()
        
        return stats
    
    def get_categorical_stats(self, df: pd.DataFrame) -> Dict[str, Dict]:
        """
        Get statistics for categorical columns.
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            Dictionary with categorical statistics
        """
        categorical_cols = self.data_config.get('categorical_columns', [])
        existing_cols = [col for col in categorical_cols if col in df.columns]
        
        if not existing_cols:
            existing_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        stats = {}
        for col in existing_cols:
            stats[col] = {
                'unique_values': int(df[col].nunique()),
                'value_counts': df[col].value_counts().to_dict(),
                'mode': df[col].mode().iloc[0] if not df[col].mode().empty else None
            }
        
        return stats
    
    def get_target_distribution(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get target variable distribution.
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            Dictionary with target distribution
        """
        target_col = self.data_config.get('target_column', 'loan_status')
        
        if target_col not in df.columns:
            return {}
        
        distribution = {
            'value_counts': df[target_col].value_counts().to_dict(),
            'percentage': (df[target_col].value_counts(normalize=True) * 100).round(2).to_dict(),
            'class_balance': 'balanced' if abs(df[target_col].value_counts(normalize=True).diff().iloc[-1]) < 0.1 else 'imbalanced'
        }
        
        return distribution
    
    def get_correlation_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Get correlation matrix for numerical columns.
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            Correlation matrix DataFrame
        """
        numerical_cols = self.data_config.get('numerical_columns', [])
        target_col = self.data_config.get('target_column', 'loan_status')
        
        existing_cols = [col for col in numerical_cols if col in df.columns]
        if target_col in df.columns:
            existing_cols.append(target_col)
        
        if not existing_cols:
            existing_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        return df[existing_cols].corr()
    
    def plot_distributions(self, df: pd.DataFrame, save_path: Optional[Path] = None) -> None:
        """
        Plot distributions for numerical columns.
        
        Args:
            df: DataFrame to analyze
            save_path: Path to save the plot
        """
        numerical_cols = self.data_config.get('numerical_columns', [])
        existing_cols = [col for col in numerical_cols if col in df.columns][:12]  # Limit to 12
        
        if not existing_cols:
            existing_cols = df.select_dtypes(include=[np.number]).columns.tolist()[:12]
        
        n_cols = 3
        n_rows = (len(existing_cols) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 and n_cols == 1 else axes
        
        for i, col in enumerate(existing_cols):
            axes[i].hist(df[col], bins=30, edgecolor='black', alpha=0.7)
            axes[i].set_title(f'Distribution of {col}')
            axes[i].set_xlabel(col)
            axes[i].set_ylabel('Frequency')
        
        # Hide empty subplots
        for j in range(len(existing_cols), len(axes)):
            axes[j].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path / 'numerical_distributions.png', dpi=150, bbox_inches='tight')
            logger.info(f"Numerical distributions saved to: {save_path / 'numerical_distributions.png'}")
        
        plt.close()
    
    def plot_categorical_distributions(self, df: pd.DataFrame, save_path: Optional[Path] = None) -> None:
        """
        Plot distributions for categorical columns.
        
        Args:
            df: DataFrame to analyze
            save_path: Path to save the plot
        """
        categorical_cols = self.data_config.get('categorical_columns', [])
        existing_cols = [col for col in categorical_cols if col in df.columns]
        
        if not existing_cols:
            existing_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        n_cols = min(3, len(existing_cols))
        n_rows = (len(existing_cols) + n_cols - 1) // n_cols
        
        if n_rows == 0:
            return
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
        
        if len(existing_cols) == 1:
            axes = [axes]
        else:
            axes = axes.flatten() if n_rows > 1 else axes
        
        for i, col in enumerate(existing_cols):
            df[col].value_counts().plot(kind='bar', ax=axes[i], edgecolor='black')
            axes[i].set_title(f'Distribution of {col}')
            axes[i].set_xlabel(col)
            axes[i].set_ylabel('Count')
            axes[i].tick_params(axis='x', rotation=45)
        
        # Hide empty subplots
        for j in range(len(existing_cols), len(axes) if hasattr(axes, '__len__') else 1):
            axes[j].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path / 'categorical_distributions.png', dpi=150, bbox_inches='tight')
            logger.info(f"Categorical distributions saved to: {save_path / 'categorical_distributions.png'}")
        
        plt.close()
    
    def plot_target_distribution(self, df: pd.DataFrame, save_path: Optional[Path] = None) -> None:
        """
        Plot target variable distribution.
        
        Args:
            df: DataFrame to analyze
            save_path: Path to save the plot
        """
        target_col = self.data_config.get('target_column', 'loan_status')
        
        if target_col not in df.columns:
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Count plot
        df[target_col].value_counts().plot(kind='bar', ax=axes[0], edgecolor='black', color=['#ff7f0e', '#1f77b4'])
        axes[0].set_title(f'Target Distribution: {target_col}')
        axes[0].set_xlabel(target_col)
        axes[0].set_ylabel('Count')
        
        # Pie chart
        df[target_col].value_counts().plot(kind='pie', ax=axes[1], autopct='%1.1f%%', colors=['#ff7f0e', '#1f77b4'])
        axes[1].set_title(f'Target Percentage: {target_col}')
        axes[1].set_ylabel('')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path / 'target_distribution.png', dpi=150, bbox_inches='tight')
            logger.info(f"Target distribution saved to: {save_path / 'target_distribution.png'}")
        
        plt.close()
    
    def plot_correlation_heatmap(self, df: pd.DataFrame, save_path: Optional[Path] = None) -> None:
        """
        Plot correlation heatmap.
        
        Args:
            df: DataFrame to analyze
            save_path: Path to save the plot
        """
        corr_matrix = self.get_correlation_matrix(df)
        
        fig, ax = plt.subplots(figsize=(14, 12))
        
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                   center=0, ax=ax, square=True, linewidths=0.5)
        
        ax.set_title('Correlation Heatmap', fontsize=14)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path / 'correlation_heatmap.png', dpi=150, bbox_inches='tight')
            logger.info(f"Correlation heatmap saved to: {save_path / 'correlation_heatmap.png'}")
        
        plt.close()
    
    def plot_feature_vs_target(self, df: pd.DataFrame, save_path: Optional[Path] = None) -> None:
        """
        Plot features vs target.
        
        Args:
            df: DataFrame to analyze
            save_path: Path to save the plot
        """
        target_col = self.data_config.get('target_column', 'loan_status')
        numerical_cols = self.data_config.get('numerical_columns', [])
        existing_cols = [col for col in numerical_cols if col in df.columns][:9]
        
        if not existing_cols or target_col not in df.columns:
            return
        
        n_cols = 3
        n_rows = (len(existing_cols) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 and n_cols == 1 else axes
        
        for i, col in enumerate(existing_cols):
            sns.boxplot(data=df, x=target_col, y=col, ax=axes[i])
            axes[i].set_title(f'{col} vs {target_col}')
        
        for j in range(len(existing_cols), len(axes)):
            axes[j].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path / 'feature_vs_target.png', dpi=150, bbox_inches='tight')
            logger.info(f"Feature vs target saved to: {save_path / 'feature_vs_target.png'}")
        
        plt.close()
    
    def generate_report(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate comprehensive analysis report.
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            Dictionary with analysis report
        """
        report = {
            'basic_stats': self.get_basic_stats(df),
            'numerical_stats': self.get_numerical_stats(df).to_dict(),
            'categorical_stats': self.get_categorical_stats(df),
            'target_distribution': self.get_target_distribution(df),
            'high_correlations': []
        }
        
        # Find high correlations
        corr_matrix = self.get_correlation_matrix(df)
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                if abs(corr_matrix.iloc[i, j]) > 0.7:
                    report['high_correlations'].append({
                        'feature_1': corr_matrix.columns[i],
                        'feature_2': corr_matrix.columns[j],
                        'correlation': round(corr_matrix.iloc[i, j], 3)
                    })
        
        return report
    
    def run(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Run complete data analysis pipeline.
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            Analysis report dictionary
        """
        logger.info("Starting data analysis pipeline...")
        
        # Create artifact directory
        self.artifact_path = get_artifact_path("data", "analysis")
        plots_dir = self.artifact_path / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate plots
        logger.info("Generating plots...")
        self.plot_distributions(df, plots_dir)
        self.plot_categorical_distributions(df, plots_dir)
        self.plot_target_distribution(df, plots_dir)
        self.plot_correlation_heatmap(df, plots_dir)
        self.plot_feature_vs_target(df, plots_dir)
        
        # Generate report
        logger.info("Generating analysis report...")
        report = self.generate_report(df)
        
        # Save report
        report_file = self.artifact_path / "analysis_report.json"
        
        # Convert numpy types for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_numpy(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(i) for i in obj]
            elif isinstance(obj, tuple):
                return tuple(convert_numpy(i) for i in obj)
            return obj
        
        report_serializable = convert_numpy(report)
        
        with open(report_file, 'w') as f:
            json.dump(report_serializable, f, indent=2)
        
        logger.info(f"Analysis report saved to: {report_file}")
        logger.info(f"Analysis artifacts saved to: {self.artifact_path}")
        logger.info("Data analysis pipeline completed successfully!")
        
        return report


if __name__ == "__main__":
    setup_logging("data_analysis")
    
    # Load data
    from src.data.ingestion import DataIngestion
    
    ingestion = DataIngestion()
    df = ingestion.load_data()
    
    # Run analysis
    analysis = DataAnalysis()
    report = analysis.run(df)
    
    print("\n=== Analysis Summary ===")
    print(f"Shape: {report['basic_stats']['shape']}")
    print(f"Missing Values: {sum(report['basic_stats']['missing_values'].values())}")
    print(f"Target Distribution: {report['target_distribution']}")
