import pickle
from pathlib import Path
from typing import Optional
import numpy as np

class EmbeddingCache:
    """Manages serialization/deserialization of embeddings to disk."""
    
    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
    def save(self, name: str, embeddings: np.ndarray, ids: list):
        """Save embeddings and corresponding IDs."""
        cache_path = self.cache_dir / f"{name}.pkl"
        with open(cache_path, "wb") as f:
            pickle.dump({"embeddings": embeddings, "ids": ids}, f)
            
    def load(self, name: str) -> Optional[dict]:
        """Load cached embeddings and IDs."""
        cache_path = self.cache_dir / f"{name}.pkl"
        if cache_path.exists():
            with open(cache_path, "rb") as f:
                return pickle.load(f)
        return None
