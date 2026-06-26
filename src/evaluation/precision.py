def recall_at_k(actual: list, predicted: list, k: int) -> float:
    """Calculate Recall@K."""
    if not actual:
        return 0.0
    if len(predicted) > k:
        predicted = predicted[:k]
    hits = len(set(actual) & set(predicted))
    return hits / len(actual)
