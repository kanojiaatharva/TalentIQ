class TextNormalizer:
    """Handles lowercasing, stopword removal, and normalization."""
    
    @staticmethod
    def normalize_skills(skills: list) -> list:
        """Standardize skills to lowercase and strip whitespaces."""
        return [str(s).strip().lower() for s in skills if s]
