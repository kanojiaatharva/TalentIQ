from pathlib import Path
import re

def clean_filename(name: str) -> str:
    """Sanitize filenames to avoid security vulnerabilities."""
    return re.sub(r"[^a-zA-Z0-9_.-]", "", name)

def ensure_dir(path: Path) -> Path:
    """Ensure directory exists and return the path."""
    path.mkdir(parents=True, exist_ok=True)
    return path
