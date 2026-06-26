#!/usr/bin/env python3
import sys
from pathlib import Path

# Add root directory to python path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.submission.validator import validate_submission

def main():
    if len(sys.argv) != 2:
        print("Usage: python scripts/validate_submission.py <participant_id>.csv")
        sys.exit(1)

    errors = validate_submission(sys.argv[1])
    if errors:
        print(f"Validation failed ({len(errors)} issue(s)):\n")
        for e in errors:
            print(f"- {e}")
        sys.exit(1)

    print("Submission is valid.")

if __name__ == "__main__":
    main()
