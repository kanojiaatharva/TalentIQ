# TalentIQ

TalentIQ is a modular, high-performance semantic resume ranking pipeline. It is designed to match candidates to job descriptions by evaluating semantic similarity, candidate skills, experience signals, and custom ranking weights.

## Repository Structure

- `configs/` — Central configurations, constants, weights, and logging settings.
- `data/` — Data directory containing raw files, processed features, cache, and embeddings.
- `docs/` — Architecture, methodology, and pipeline documentation.
- `notebooks/` — Jupyter notebooks for EDA, feature analysis, model analysis, and error analysis.
- `outputs/` — Folder for intermediate predictions, experiments, logs, and final submission CSVs.
- `scripts/` — Executable pipelines and task runners.
- `src/` — Modular Python library including:
  - `core/` — Core models, custom exceptions, data loaders, parsers, and logger.
  - `preprocessing/` — Cleaning, normalization, and feature engineering.
  - `retrieval/` — Embedding generation, embedding cache, and vector store.
  - `ranking/` — Scoring models, penalties, explanation, and reason generator.
  - `submission/` — Submission generator, validation, and exporters.
  - `evaluation/` — NDCG, MAP, Precision, and benchmark harnesses.
- `tests/` — Unit tests for pipeline components.

## Getting Started

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Copy the example environment variables:
   ```bash
   cp .env.example .env
   ```
3. Run the candidate ranking pipeline:
   ```bash
   python scripts/rank_candidates.py
   ```
4. Validate the output submission:
   ```bash
   python scripts/validate_submission.py outputs/submissions/submission.csv
   ```
