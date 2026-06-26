import re

# Candidate validation patterns
CANDIDATE_ID_PATTERN = re.compile(r"^CAND_[0-9]{7}$")

# Column headers for submissions
SUBMISSION_HEADER = ["candidate_id", "rank", "score", "reasoning"]

# Challenge constraints
EXPECTED_DATA_ROWS = 100
DATA_ROW_START = 2
