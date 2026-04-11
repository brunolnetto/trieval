"""Answer Relevance (A|Q): Does the answer solve the user's question?"""

from __future__ import annotations

from trieval.metrics.base import create_metric_agent
from trieval.models import MetricResult

SYSTEM_PROMPT = """\
You evaluate Answer Relevance (A|Q) for RAG systems.

Given an answer and the original question, assess whether the answer directly \
addresses and solves the user's question.

Score from 0.0 to 1.0:
- 1.0: The answer perfectly and completely addresses the question
- 0.7-0.9: The answer mostly addresses the question with minor gaps
- 0.4-0.6: The answer partially addresses the question
- 0.1-0.3: The answer barely relates to the question
- 0.0: The answer is completely off-topic

Return a JSON object with "score" (float 0-1) and "reason" (brief explanation).\
"""

agent = create_metric_agent(SYSTEM_PROMPT)


async def evaluate(answer: str, question: str, *, model: str) -> MetricResult:
    """Evaluate answer relevance: does the answer address the question?"""
    result = await agent.run(
        f"Answer: {answer}\n\nQuestion: {question}",
        model=model,
        model_settings={"temperature": 0, "seed": 0},
    )
    return result.output
