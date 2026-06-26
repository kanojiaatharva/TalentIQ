import json
from pathlib import Path
from typing import Generator, Dict, Any
from src.core.models import Candidate
from src.core.exceptions import DataLoaderError

class ChunkedDataLoader:
    """Loads large JSON Lines dataset in chunks to optimize memory usage."""
    
    def __init__(self, file_path: Path, chunk_size: int = 1000):
        self.file_path = Path(file_path)
        self.chunk_size = chunk_size
        if not self.file_path.exists():
            raise DataLoaderError(f"Data file does not exist: {file_path}")
            
    def iter_raw_lines(self) -> Generator[Dict[str, Any], None, None]:
        """Yields raw dictionary objects line by line."""
        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)
        except Exception as e:
            raise DataLoaderError(f"Error reading JSONL file: {e}")
            
    def iter_candidates(self) -> Generator[Candidate, None, None]:
        """Yields validated Candidate pydantic models."""
        for raw_dict in self.iter_raw_lines():
            try:
                # Basic mapping or transformation can happen here
                yield Candidate(**raw_dict)
            except Exception as e:
                # Log or handle invalid candidate structures
                continue
