import pandas as pd
from typing import List, Dict, Any
from src.ranking.reason_generator import ReasoningGenerator
from src.core.models import Candidate

class SubmissionGenerator:
    """Prepares ranking results into the standardized challenge format."""
    
    @staticmethod
    def build_submission(ranked_list: List[Dict[str, Any]], candidate_map: Dict[str, Candidate]) -> pd.DataFrame:
        """Generate a Pandas DataFrame formatted for submission."""
        rows = []
        for item in ranked_list:
            cid = item["candidate_id"]
            rank = item["rank"]
            score = item["score"]
            candidate = candidate_map[cid]
            
            reason = ReasoningGenerator.generate_reason(candidate, score, rank)
            
            rows.append({
                "candidate_id": cid,
                "rank": rank,
                "score": round(score, 4),
                "reasoning": reason
            })
        return pd.DataFrame(rows)
