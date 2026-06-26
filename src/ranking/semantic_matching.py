import numpy as np
from src.retrieval.embedding_model import ResumeEmbeddingModel
from src.retrieval.similarity import compute_cosine_similarity

class SemanticMatcher:
    """Evaluates semantic similarity between job and candidate profiles."""
    
    def __init__(self, embedding_model: ResumeEmbeddingModel):
        self.model = embedding_model
        
    def score_candidates(self, job_text: str, candidate_texts: list) -> np.ndarray:
        """Encode job and resumes, then evaluate cosine similarity."""
        job_emb = self.model.encode_texts([job_text])[0]
        cand_embs = self.model.encode_texts(candidate_texts)
        return compute_cosine_similarity(job_emb, cand_embs)
