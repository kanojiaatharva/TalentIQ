import os
from pathlib import Path
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]

class Config:
    """Central configuration manager for the TalentIQ project."""
    
    def __init__(self):
        self.root_dir = ROOT_DIR
        self.configs_dir = ROOT_DIR / "configs"
        self.data_dir = ROOT_DIR / "data"
        self.outputs_dir = ROOT_DIR / "outputs"
        
        # Load environment variables
        self.log_level = os.getenv("LOG_LEVEL", "INFO")
        self.embedding_model_name = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
        
        # Centralized paths
        self.raw_data_path = self.data_dir / "raw"
        self.processed_data_path = self.data_dir / "processed"
        self.cache_path = self.data_dir / "cache"
        self.embeddings_path = self.data_dir / "embeddings"
        
        # Weights configuration path
        self.weights_path = self.configs_dir / "weights.py"
        
    def get_logging_config(self) -> dict:
        """Load logging configuration dictionary."""
        logging_yaml = self.configs_dir / "logging.yaml"
        if logging_yaml.exists():
            with open(logging_yaml, "r") as f:
                return yaml.safe_load(f)
        return {}

settings = Config()
