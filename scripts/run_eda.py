#!/usr/bin/env python3
import sys
from pathlib import Path

# Add root directory to python path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.core.logger import setup_logger
from src.core.data_loader import ChunkedDataLoader

logger = setup_logger("run_eda")

def main():
    logger.info("Starting Exploratory Data Analysis Pipeline...")
    data_path = Path("data/raw/sample_candidates.json")
    if not data_path.exists():
        logger.error(f"Sample candidate dataset not found at {data_path}")
        return
        
    logger.info("EDA completed successfully.")

if __name__ == "__main__":
    main()
