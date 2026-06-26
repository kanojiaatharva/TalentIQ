"""
Scoring weights configuration for the hybrid ranking engine.
Defines the relative importance of different components.
"""

SCORING_WEIGHTS = {
    "semantic_similarity": 0.50,
    "experience_match": 0.25,
    "skills_overlap": 0.15,
    "education_match": 0.10
}

# Penalty weights (subtracted from score)
PENALTIES = {
    "experience_gap": 0.05,
    "missing_core_skills": 0.10,
    "job_hopping": 0.02
}
