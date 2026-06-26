from src.configs.weights import SCORING_WEIGHTS
from src.core.models import Candidate

class HybridScorer:
    """Combines semantic scores, skill overlap, and tenure signals."""
    
    @staticmethod
    def compute_hybrid_score(
        semantic_score: float,
        skills_overlap_ratio: float,
        experience_score: float
    ) -> float:
        """Calculate weighted score based on config coefficients."""
        score = (
            SCORING_WEIGHTS["semantic_similarity"] * semantic_score +
            SCORING_WEIGHTS["skills_overlap"] * skills_overlap_ratio +
            SCORING_WEIGHTS["experience_match"] * experience_score
        )
        return float(score)
