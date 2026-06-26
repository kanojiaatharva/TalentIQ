import pandas as pd
from pathlib import Path

class SubmissionExporter:
    """Safely writes out CSV submissions according to specifications."""
    
    @staticmethod
    def export_csv(df: pd.DataFrame, output_path: Path):
        """Export submission DataFrame to UTF-8 encoded CSV file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # Row 1 header, no index, utf-8, standard newline
        df.to_csv(output_path, index=False, encoding="utf-8", newline="")
