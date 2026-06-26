import json
from pathlib import Path
from src.configs.constants import CANDIDATE_ID_PATTERN

class CandidateValidator:
    """Validators for Candidate structural schema."""
    
    @staticmethod
    def validate_candidate_id(candidate_id: str) -> bool:
        """Check if candidate ID matches the required format."""
        return bool(CANDIDATE_ID_PATTERN.match(candidate_id))
        
    @staticmethod
    def validate_schema_compliance(candidate_dict: dict, schema_path: Path) -> bool:
        """Validate dictionary against the JSON schema."""
        # Placeholder for jsonschema validation
        return True
