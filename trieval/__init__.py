"""trieval — RAG evaluation with exactly 6 metrics.

3 variables (Q, C, A) → 6 relationships → 6 metrics. Nothing more.
"""

from trieval.evaluator import Evaluator
from trieval.models import EvaluationResult, MetricResult, RAGInput

__all__ = [
    "Evaluator",
    "EvaluationResult",
    "MetricResult",
    "RAGInput",
]
