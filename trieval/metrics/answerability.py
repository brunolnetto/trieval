"""Question Answerability (Q|C): Can this question be answered with this context?"""

from __future__ import annotations

from trieval.metrics.base import create_metric_agent
from trieval.models import MetricResult

SYSTEM_PROMPT = """\
You evaluate Question Answerability (Q|C) for RAG systems.

Given a question and retrieved context, assess whether the context contains \
enough information to answer the question.

Score from 0.0 to 1.0:
- 1.0: The context contains everything needed to fully answer the question
- 0.7-0.9: The context contains most of what's needed, minor gaps
- 0.4-0.6: The context contains some relevant info but significant gaps
- 0.1-0.3: The context is largely insufficient to answer the question
- 0.0: The context is completely insufficient — the question cannot be answered

Return a JSON object with "score" (float 0-1) and "reason" (brief explanation).\
"""

agent = create_metric_agent(SYSTEM_PROMPT)


async def evaluate(question: str, context: str, *, model: str) -> MetricResult:
    """Evaluate answerability: can the question be answered with this context?"""
    result = await agent.run(
        f"Question: {question}\n\nContext: {context}",
        model=model,
        model_settings={"temperature": 0, "seed": 0},
    )
    return result.output
