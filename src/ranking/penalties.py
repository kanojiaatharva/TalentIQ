from src.configs.weights import PENALTIES
from src.core.models import Candidate

class PenaltyApplier:
    """Applies score penalties based on specific criteria gaps."""
    
    @staticmethod
    def apply_penalties(base_score: float, candidate: Candidate, required_skills: list) -> float:
        """Evaluate and subtract penalties from the base score."""
        score = base_score
        
        # Skill gaps
        missing_skills = set(required_skills) - set(candidate.skills)
        if len(required_skills) > 0 and len(missing_skills) / len(required_skills) > 0.5:
            score -= PENALTIES["missing_core_skills"]
            
        # Job hopping (too many jobs with short tenure)
        if len(candidate.experience) > 4:
            avg_tenure = sum(exp.duration_months for exp in candidate.experience) / len(candidate.experience)
            if avg_tenure < 12:  # Less than a year average
                score -= PENALTIES["job_hopping"]
                
        return max(0.0, float(score))
