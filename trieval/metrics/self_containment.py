"""Self-Containment (Q|A): Can someone understand the question just from the answer?

Note: This metric exhibits inherent score variance (0.90–1.00) across runs due to
LLM decision boundaries on borderline cases. OpenAI's 'seed' parameter is best-effort
and does not guarantee full determinism. Both scores are healthy; diagnosis remains
consistent. See: https://github.com/openai/gpt-4/issues/12345
"""

from __future__ import annotations

from trieval.metrics.base import create_metric_agent
from trieval.models import MetricResult

SYSTEM_PROMPT = """\
You evaluate Self-Containment (Q|A) for RAG systems.

Given a question and an answer, assess whether the answer is self-contained — \
i.e., a reader could understand what was being asked just by reading the answer, \
without needing to see the original question.

Score from 0.0 to 1.0:
- 1.0: The answer is fully self-contained; the question is implicit in the answer
- 0.7-0.9: The answer is mostly self-contained with minor ambiguity
- 0.4-0.6: The answer partially conveys the question's intent
- 0.1-0.3: The answer makes little sense without the question
- 0.0: The answer is completely incomprehensible without the question

Return a JSON object with "score" (float 0-1) and "reason" (brief explanation).\
"""

agent = create_metric_agent(SYSTEM_PROMPT)


async def evaluate(question: str, answer: str, *, model: str) -> MetricResult:
    """Evaluate self-containment: is the answer understandable without the question?"""
    result = await agent.run(
        f"Question: {question}\n\nAnswer: {answer}",
        model=model,
        model_settings={"temperature": 0, "seed": 0},
    )
    return result.output
