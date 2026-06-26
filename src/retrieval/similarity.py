from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def compute_cosine_similarity(query_vector: np.ndarray, doc_vectors: np.ndarray) -> np.ndarray:
    """Calculate cosine similarity between query and database of documents."""
    if query_vector.ndim == 1:
        query_vector = query_vector.reshape(1, -1)
    return cosine_similarity(query_vector, doc_vectors)[0]
