import re

class TextCleaner:
    """Preprocesses raw resume and job text for NLP tasks."""
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Remove markdown, HTML, and extra whitespaces."""
        if not text:
            return ""
        # Strip HTML tags
        text = re.sub(r"<[^>]*>", " ", text)
        # Remove multiple newlines and spaces
        text = re.sub(r"\s+", " ", text)
        return text.strip()
