import pandas as pd
from typing import List, Dict, Any

class EDARunner:
    """Generates descriptive statistics on candidate and job datasets."""
    
    @staticmethod
    def calculate_skills_distribution(candidates: List[dict]) -> Dict[str, int]:
        """Count skills frequencies across candidates."""
        freqs = {}
        for c in candidates:
            for s in c.get("skills", []):
                freqs[s] = freqs.get(s, 0) + 1
        return dict(sorted(freqs.items(), key=lambda x: x[1], reverse=True))
