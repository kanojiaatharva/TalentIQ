import numpy as np

class EvaluatorMetrics:
    """Common information retrieval validation metrics."""
    
    @staticmethod
    def precision_at_k(actual: list, predicted: list, k: int) -> float:
        """Evaluate Precision@K."""
        if len(predicted) > k:
            predicted = predicted[:k]
        hits = len(set(actual) & set(predicted))
        return hits / k
