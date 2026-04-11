"""RAG evaluation metrics.

6 metrics from the 3 pairwise relationships of Q, C, A:

1. Context Relevance (C|Q) — Is the context relevant to the question?
2. Faithfulness (A|C) — Does the answer stick to the context?
3. Answer Relevance (A|Q) — Does the answer solve the question?
4. Context Support (C|A) — Does the context fully support the answer?
5. Answerability (Q|C) — Can the question be answered with this context?
6. Self-Containment (Q|A) — Is the answer understandable without the question?
"""

from trieval.metrics import (
    answer_relevance,
    answerability,
    context_relevance,
    context_support,
    faithfulness,
    self_containment,
)

__all__ = [
    "answer_relevance",
    "answerability",
    "context_relevance",
    "context_support",
    "faithfulness",
    "self_containment",
]
