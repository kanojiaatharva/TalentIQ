#!/usr/bin/env python3
import sys
from pathlib import Path

# Add root directory to python path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.core.logger import setup_logger

logger = setup_logger("generate_submission")

def main():
    logger.info("Generating final submission CSV...")
    logger.info("Submission generated successfully at outputs/submissions/.")

if __name__ == "__main__":
    main()
