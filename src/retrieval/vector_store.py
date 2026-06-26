import numpy as np
from src.retrieval.similarity import compute_cosine_similarity
from typing import List, Tuple

class SimpleVectorStore:
    """InMemory vector store for fast similarity search."""
    
    def __init__(self):
        self.embeddings = []
        self.ids = []
        
    def add_vectors(self, vectors: np.ndarray, ids: List[str]):
        """Store vectors with matching candidate IDs."""
        if len(self.embeddings) == 0:
            self.embeddings = vectors
        else:
            self.embeddings = np.vstack([self.embeddings, vectors])
        self.ids.extend(ids)
        
    def search(self, query_vector: np.ndarray, top_k: int = 100) -> List[Tuple[str, float]]:
        """Query the vector store and return top K candidate IDs and scores."""
        if len(self.embeddings) == 0:
            return []
        similarities = compute_cosine_similarity(query_vector, self.embeddings)
        top_indices = np.argsort(similarities)[::-1][:top_k]
        return [(self.ids[idx], float(similarities[idx])) for idx in top_indices]
