from src.core.models import Candidate, JobDescription
from src.ranking.hybrid_scoring import HybridScorer
from src.ranking.penalties import PenaltyApplier
from typing import List, Dict, Any

class RankingEngine:
    """Coordinates retrieval, scoring, and sorting of candidates."""
    
    def __init__(self, job: JobDescription):
        self.job = job
        
    def rank_candidates(self, candidates: List[Candidate], semantic_scores: Dict[str, float]) -> List[Dict[str, Any]]:
        """Compute final scores, sort candidates, and apply tie-breaker rules."""
        scored_candidates = []
        for cand in candidates:
            sem_score = semantic_scores.get(cand.candidate_id, 0.0)
            
            # Simple placeholder calculations
            skills_overlap = len(set(self.job.required_skills) & set(cand.skills)) / max(len(self.job.required_skills), 1)
            exp_months = sum(e.duration_months for e in cand.experience)
            exp_score = min(exp_months / 120.0, 1.0) # Normalise up to 10 years
            
            base_score = HybridScorer.compute_hybrid_score(sem_score, skills_overlap, exp_score)
            final_score = PenaltyApplier.apply_penalties(base_score, cand, self.job.required_skills)
            
            scored_candidates.append({
                "candidate_id": cand.candidate_id,
                "score": final_score
            })
            
        # Sort by score descending, tie-break by candidate_id ascending
        scored_candidates.sort(key=lambda x: (-x["score"], x["candidate_id"]))
        
        # Assign ranks (1-indexed)
        for rank, item in enumerate(scored_candidates, 1):
            item["rank"] = rank
            
        return scored_candidates
