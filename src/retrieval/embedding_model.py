from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np

class ResumeEmbeddingModel:
    """Wrapper around SentenceTransformers for encoding text."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        
    def encode_texts(self, texts: List[str]) -> np.ndarray:
        """Generate dense embeddings for a list of strings."""
        return self.model.encode(texts, show_progress_bar=True)
