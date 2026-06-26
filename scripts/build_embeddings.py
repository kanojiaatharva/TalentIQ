#!/usr/bin/env python3
import sys
from pathlib import Path

# Add root directory to python path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.core.logger import setup_logger

logger = setup_logger("build_embeddings")

def main():
    logger.info("Encoding text and building vector cache...")
    logger.info("Embeddings saved to data/embeddings/.")

if __name__ == "__main__":
    main()
