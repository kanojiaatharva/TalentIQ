"""
Skill and Role taxonomies used for classification and feature engineering.
"""

SKILL_TAXONOMY = {
    "Software Engineering": ["Python", "Java", "C++", "Rust", "Git", "Docker", "Kubernetes", "CI/CD"],
    "Data Science": ["Python", "R", "SQL", "Pandas", "Scikit-Learn", "TensorFlow", "PyTorch", "NLP", "LLM"],
    "Data Engineering": ["Spark", "Hadoop", "Airflow", "Kafka", "SQL", "ETL", "Snowflake", "Databricks"],
    "Product Management": ["Agile", "Scrum", "Jira", "Roadmapping", "Product Strategy", "UX/UI"],
}

ROLE_MAPPINGS = {
    "data_scientist": ["Data Scientist", "Machine Learning Engineer", "AI Researcher"],
    "software_engineer": ["Software Engineer", "Backend Developer", "Frontend Developer", "Fullstack Engineer"],
}
