"""
Utility functions for loading configuration and common operations.
"""

import os
import yaml
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

# Setup base paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def setup_logging(log_name: str = "mlops") -> logging.Logger:
    """Setup logging configuration."""
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"{log_name}_{timestamp}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(log_name)


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = CONFIG_PATH
    else:
        config_path = Path(config_path)
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def create_directories(config: Dict[str, Any]) -> None:
    """Create necessary directories for the project."""
    paths = config.get('paths', {})
    
    directories = [
        paths.get('processed_data', 'data/processed'),
        paths.get('artifacts_dir', 'artifacts'),
        paths.get('models_dir', 'artifacts/models'),
        paths.get('plots_dir', 'artifacts/plots'),
        paths.get('reports_dir', 'artifacts/reports'),
        paths.get('logs_dir', 'logs'),
    ]
    
    for directory in directories:
        dir_path = PROJECT_ROOT / directory
        dir_path.mkdir(parents=True, exist_ok=True)


def get_artifact_path(model_name: str, artifact_type: str = "training") -> Path:
    """
    Generate artifact path for a specific model and artifact type.
    
    Args:
        model_name: Name of the model (e.g., 'xgboost', 'lightgbm')
        artifact_type: Type of artifact ('training', 'tuning', 'evaluation')
    
    Returns:
        Path to artifact directory
    """
    config = load_config()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    artifacts_dir = PROJECT_ROOT / config['paths']['artifacts_dir']
    artifact_path = artifacts_dir / f"{artifact_type}_{model_name}_{timestamp}"
    artifact_path.mkdir(parents=True, exist_ok=True)
    
    return artifact_path


def save_artifact_metadata(artifact_path: Path, metadata: Dict[str, Any]) -> None:
    """Save metadata for an artifact."""
    metadata_file = artifact_path / "metadata.yaml"
    
    with open(metadata_file, 'w') as f:
        yaml.dump(metadata, f, default_flow_style=False)


def load_artifact_metadata(artifact_path: Path) -> Dict[str, Any]:
    """Load metadata for an artifact."""
    metadata_file = artifact_path / "metadata.yaml"
    
    with open(metadata_file, 'r') as f:
        metadata = yaml.safe_load(f)
    
    return metadata


if __name__ == "__main__":
    # Test configuration loading
    config = load_config()
    print("Configuration loaded successfully!")
    print(f"Project name: {config['project']['name']}")
    
    # Create directories
    create_directories(config)
    print("Directories created successfully!")
