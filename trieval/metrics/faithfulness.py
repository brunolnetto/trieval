"""Faithfulness (A|C): Does the answer stick to the context?"""

from __future__ import annotations

from trieval.metrics.base import create_metric_agent
from trieval.models import MetricResult

SYSTEM_PROMPT = """\
You evaluate Faithfulness (A|C) for RAG systems.

Given an answer and the context it was generated from, assess whether the answer \
is faithful to the context — i.e., it does not hallucinate or introduce claims \
not supported by the context.

Score from 0.0 to 1.0:
- 1.0: Every claim in the answer is directly supported by the context
- 0.7-0.9: Most claims are supported, minor unsupported additions
- 0.4-0.6: Mix of supported and unsupported claims
- 0.1-0.3: Most claims are not supported by the context
- 0.0: The answer completely contradicts or ignores the context

Return a JSON object with "score" (float 0-1) and "reason" (brief explanation).\
"""

agent = create_metric_agent(SYSTEM_PROMPT)


async def evaluate(answer: str, context: str, *, model: str) -> MetricResult:
    """Evaluate faithfulness: does the answer stick to the context?"""
    result = await agent.run(
        f"Answer: {answer}\n\nContext: {context}",
        model=model,
        model_settings={"temperature": 0, "seed": 0},
    )
    return result.output
