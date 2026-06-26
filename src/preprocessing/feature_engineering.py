from src.core.models import Candidate, Experience
from typing import List

class FeatureExtractor:
    """Extracts structured features from Candidate profiles."""
    
    @staticmethod
    def calculate_total_experience_months(candidate: Candidate) -> int:
        """Sum experience duration across all jobs."""
        return sum(exp.duration_months for exp in candidate.experience)

    @staticmethod
    def extract_key_signals(candidate: Candidate) -> dict:
        """Extract advanced signals (e.g. tenure consistency, leadership roles)."""
        total_exp = FeatureExtractor.calculate_total_experience_months(candidate)
        return {
            "total_experience_years": total_exp / 12.0,
            "job_count": len(candidate.experience),
            "average_job_tenure_months": total_exp / max(len(candidate.experience), 1)
        }
