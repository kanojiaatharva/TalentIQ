from src.core.models import JobDescription

class JobDescriptionParser:
    """Parses unstructured job description text into structured JobDescription."""
    
    @staticmethod
    def parse_job_text(title: str, text: str) -> JobDescription:
        """Parse text using simple heuristic rule matching."""
        # Placeholder parsing logic
        return JobDescription(
            job_id="JOB_001",
            title=title,
            description=text,
            required_skills=[],
            preferred_skills=[]
        )
