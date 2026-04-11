"""LangGraph evaluation workflow.

Orchestrates all 6 metric evaluations as a directed graph:

    START → evaluate_metrics → diagnose_failures → END

The evaluate node runs all 6 pydantic-ai agents concurrently.
The diagnose node maps low scores to retrieval/generation/e2e categories.
"""

from __future__ import annotations

import asyncio
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from trieval.metrics import (
    answer_relevance,
    answerability,
    context_relevance,
    context_support,
    faithfulness,
    self_containment,
)
from trieval.models import MetricResult


class EvalState(TypedDict):
    """State flowing through the evaluation graph."""

    question: str
    context: str
    answer: str
    model: str
    results: dict[str, MetricResult]
    diagnosis: list[str]


async def evaluate_metrics(state: EvalState) -> dict[str, Any]:
    """Run all 6 metric agents concurrently."""
    q, c, a, model = state["question"], state["context"], state["answer"], state["model"]

    cr, ff, ar, cs, qa, sc = await asyncio.gather(
        context_relevance.evaluate(q, c, model=model),
        faithfulness.evaluate(a, c, model=model),
        answer_relevance.evaluate(a, q, model=model),
        context_support.evaluate(c, a, model=model),
        answerability.evaluate(q, c, model=model),
        self_containment.evaluate(q, a, model=model),
    )

    return {
        "results": {
            "context_relevance": cr,
            "faithfulness": ff,
            "answer_relevance": ar,
            "context_support": cs,
            "answerability": qa,
            "self_containment": sc,
        }
    }


def diagnose_failures(state: EvalState) -> dict[str, Any]:
    """Categorize failures into retrieval, generation, or end-to-end issues."""
    results = state["results"]
    threshold = 0.5
    issues: list[str] = []

    retrieval_score = (
        results["context_relevance"].score + results["answerability"].score
    ) / 2
    generation_score = (
        results["faithfulness"].score + results["answer_relevance"].score
    ) / 2

    if retrieval_score < threshold:
        issues.append("Retrieval issues: context is not well-matched to the question")
    if generation_score < threshold:
        issues.append("Generation issues: answer quality is below threshold")
    if (
        results["context_support"].score < threshold
        and results["faithfulness"].score >= threshold
    ):
        issues.append(
            "End-to-end mismatch: answer is faithful but context doesn't fully support it"
        )
    if results["self_containment"].score < threshold:
        issues.append("Self-containment issue: answer requires the question for understanding")
    if not issues:
        issues.append("All metrics healthy")

    return {"diagnosis": issues}


def build_graph() -> StateGraph:
    """Build the evaluation graph."""
    builder = StateGraph(EvalState)
    builder.add_node("evaluate_metrics", evaluate_metrics)
    builder.add_node("diagnose_failures", diagnose_failures)
    builder.add_edge(START, "evaluate_metrics")
    builder.add_edge("evaluate_metrics", "diagnose_failures")
    builder.add_edge("diagnose_failures", END)
    return builder


def compile_graph() -> Any:
    """Build and compile the evaluation graph, ready to invoke."""
    return build_graph().compile()
