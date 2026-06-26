class ScoreExplainer:
    """Provides breakdowns and feature contributions to the ranking score."""
    
    @staticmethod
    def explain_score(semantic_score: float, skills_overlap: float, experience_score: float) -> dict:
        """Evaluate raw contributions of features to the final score."""
        return {
            "semantic_contribution": semantic_score,
            "skills_contribution": skills_overlap,
            "experience_contribution": experience_score
        }
