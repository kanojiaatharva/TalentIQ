from src.core.models import Candidate

class ReasoningGenerator:
    """Generates professional justification text for candidate rankings."""
    
    @staticmethod
    def generate_reason(candidate: Candidate, score: float, rank: int) -> str:
        """Assemble text explaining why the candidate matches the job description."""
        total_exp = sum(exp.duration_months for exp in candidate.experience) // 12
        skills_str = ", ".join(candidate.skills[:3])
        return (
            f"Ranked #{rank} with a score of {score:.4f}. "
            f"Candidate has {total_exp} years of relevant experience. "
            f"Demonstrates core competency in: {skills_str}."
        )
