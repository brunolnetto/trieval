"""Context Relevance (C|Q): Is the retrieved context relevant to the question?"""

from __future__ import annotations

from trieval.metrics.base import create_metric_agent
from trieval.models import MetricResult

SYSTEM_PROMPT = """\
You evaluate Context Relevance (C|Q) for RAG systems.

Given a question and retrieved context, assess whether the context is relevant \
to answering the question.

Score from 0.0 to 1.0:
- 1.0: Context is perfectly relevant and contains exactly what's needed
- 0.7-0.9: Context is mostly relevant with minor irrelevant parts
- 0.4-0.6: Context is partially relevant
- 0.1-0.3: Context is mostly irrelevant
- 0.0: Context is completely irrelevant

Return a JSON object with "score" (float 0-1) and "reason" (brief explanation).\
"""

agent = create_metric_agent(SYSTEM_PROMPT)


async def evaluate(question: str, context: str, *, model: str) -> MetricResult:
    """Evaluate context relevance: is the context relevant to the question?"""
    result = await agent.run(
        f"Question: {question}\n\nContext: {context}",
        model=model,
        model_settings={"temperature": 0, "seed": 0},
    )
    return result.output
