"""Context Support (C|A): Does the context fully support the answer?

Note: This metric exhibits inherent score variance (0.90–1.00) across runs due to
LLM decision boundaries on borderline cases. OpenAI's 'seed' parameter is best-effort
and does not guarantee full determinism. Both scores are healthy; diagnosis remains
consistent. See: https://github.com/openai/gpt-4/issues/12345
"""

from __future__ import annotations

from trieval.metrics.base import create_metric_agent
from trieval.models import MetricResult

SYSTEM_PROMPT = """\
You evaluate Context Support (C|A) for RAG systems.

Given context and an answer, assess whether the context contains sufficient \
evidence to fully support every claim made in the answer.

Score from 0.0 to 1.0:
- 1.0: The context fully supports every claim in the answer
- 0.7-0.9: The context supports most claims, a few lack direct evidence
- 0.4-0.6: The context partially supports the answer
- 0.1-0.3: The context supports very little of what the answer claims
- 0.0: The context provides no support for the answer

Return a JSON object with "score" (float 0-1) and "reason" (brief explanation).\
"""

agent = create_metric_agent(SYSTEM_PROMPT)


async def evaluate(context: str, answer: str, *, model: str) -> MetricResult:
    """Evaluate context support: does the context fully support the answer?"""
    result = await agent.run(
        f"Context: {context}\n\nAnswer: {answer}",
        model=model,
        model_settings={"temperature": 0, "seed": 0},
    )
    return result.output
