"""
Quick script to run the pipeline with minimal tuning for faster execution.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline.main_pipeline import MLOpsPipeline
from src.utils.config import setup_logging

if __name__ == "__main__":
    # Setup logging
    setup_logging("quick_run")
    
    # Run pipeline with tuning skipped
    pipeline = MLOpsPipeline()
    pipeline.run_full_pipeline(skip_tuning=True, skip_drift=False)
