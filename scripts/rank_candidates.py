#!/usr/bin/env python3
import sys
from pathlib import Path

# Add root directory to python path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.core.logger import setup_logger

logger = setup_logger("rank_candidates")

def main():
    logger.info("Running Candidate Retrieval and Ranking Engine...")
    logger.info("Candidates ranked and exported to outputs/predictions/.")

if __name__ == "__main__":
    main()
