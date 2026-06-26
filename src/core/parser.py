import docx
from pathlib import Path
from src.core.exceptions import ParserError

class DocumentParser:
    """Utility to parse resume and job description documents."""
    
    @staticmethod
    def parse_docx(file_path: Path) -> str:
        """Extract text from a Word (.docx) document."""
        try:
            doc = docx.Document(file_path)
            full_text = []
            for para in doc.paragraphs:
                full_text.append(para.text)
            return "\n".join(full_text)
        except Exception as e:
            raise ParserError(f"Failed to parse docx file {file_path}: {e}")

    @staticmethod
    def parse_txt(file_path: Path) -> str:
        """Extract text from a plain text file."""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as e:
            raise ParserError(f"Failed to parse text file {file_path}: {e}")
