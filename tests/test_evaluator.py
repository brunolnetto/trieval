"""Tests for the evaluation graph and evaluator."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from trieval.evaluator import Evaluator
from trieval.graph import EvalState, diagnose_failures, evaluate_metrics
from trieval.models import MetricResult


def _mock_metric(score: float = 0.9) -> MetricResult:
    return MetricResult(score=score, reason="mock")


@pytest.fixture
def _patch_all_metrics():
    """Patch all 6 metric evaluate functions to return mock results."""
    modules = [
        "trieval.metrics.context_relevance",
        "trieval.metrics.faithfulness",
        "trieval.metrics.answer_relevance",
        "trieval.metrics.context_support",
        "trieval.metrics.answerability",
        "trieval.metrics.self_containment",
    ]
    mocks = {}
    patches = []
    for mod in modules:
        p = patch(f"{mod}.evaluate", new_callable=AsyncMock, return_value=_mock_metric())
        mocks[mod] = p.start()
        patches.append(p)
    yield mocks
    for p in patches:
        p.stop()


@pytest.mark.usefixtures("_patch_all_metrics")
async def test_evaluate_metrics_runs_all() -> None:
    state: EvalState = {
        "question": "What is X?",
        "context": "X is Y.",
        "answer": "X is Y.",
        "model": "test",
        "results": {},
        "diagnosis": [],
    }
    result = await evaluate_metrics(state)
    assert len(result["results"]) == 6
    assert all(isinstance(v, MetricResult) for v in result["results"].values())


def test_diagnose_healthy() -> None:
    state: EvalState = {
        "question": "",
        "context": "",
        "answer": "",
        "model": "",
        "results": {
            "context_relevance": _mock_metric(0.9),
            "faithfulness": _mock_metric(0.9),
            "answer_relevance": _mock_metric(0.9),
            "context_support": _mock_metric(0.9),
            "answerability": _mock_metric(0.9),
            "self_containment": _mock_metric(0.9),
        },
        "diagnosis": [],
    }
    result = diagnose_failures(state)
    assert result["diagnosis"] == ["All metrics healthy"]


def test_diagnose_retrieval_failure() -> None:
    state: EvalState = {
        "question": "",
        "context": "",
        "answer": "",
        "model": "",
        "results": {
            "context_relevance": _mock_metric(0.1),
            "faithfulness": _mock_metric(0.9),
            "answer_relevance": _mock_metric(0.9),
            "context_support": _mock_metric(0.9),
            "answerability": _mock_metric(0.2),
            "self_containment": _mock_metric(0.9),
        },
        "diagnosis": [],
    }
    result = diagnose_failures(state)
    assert any("Retrieval issues" in d for d in result["diagnosis"])


@pytest.mark.usefixtures("_patch_all_metrics")
async def test_evaluator_returns_evaluation_result() -> None:
    evaluator = Evaluator(model="test")
    result = await evaluator.evaluate(
        question="What is X?",
        context="X is Y.",
        answer="X is Y.",
    )
    assert result.overall_score == 0.9
    assert result.diagnose() == ["All metrics healthy"]


@pytest.mark.usefixtures("_patch_all_metrics")
async def test_evaluator_accepts_list_context() -> None:
    evaluator = Evaluator(model="test")
    result = await evaluator.evaluate(
        question="What is X?",
        context=["chunk 1", "chunk 2"],
        answer="X is Y.",
    )
    assert result.overall_score == 0.9


def test_diagnose_self_containment_failure() -> None:
    state: EvalState = {
        "question": "",
        "context": "",
        "answer": "",
        "model": "",
        "results": {
            "context_relevance": _mock_metric(0.9),
            "faithfulness": _mock_metric(0.9),
            "answer_relevance": _mock_metric(0.9),
            "context_support": _mock_metric(0.9),
            "answerability": _mock_metric(0.9),
            "self_containment": _mock_metric(0.2),
        },
        "diagnosis": [],
    }
    result = diagnose_failures(state)
    assert any("Self-containment" in d for d in result["diagnosis"])


def test_diagnose_multiple_issues() -> None:
    state: EvalState = {
        "question": "",
        "context": "",
        "answer": "",
        "model": "",
        "results": {
            "context_relevance": _mock_metric(0.1),
            "faithfulness": _mock_metric(0.8),
            "answer_relevance": _mock_metric(0.1),
            "context_support": _mock_metric(0.9),
            "answerability": _mock_metric(0.2),
            "self_containment": _mock_metric(0.1),
        },
        "diagnosis": [],
    }
    result = diagnose_failures(state)
    assert len(result["diagnosis"]) >= 3


def test_diagnose_high_context_support_low_faithfulness() -> None:
    """Test when context_support is high but faithfulness is low (no e2e mismatch)."""
    state: EvalState = {
        "question": "",
        "context": "",
        "answer": "",
        "model": "",
        "results": {
            "context_relevance": _mock_metric(0.9),
            "faithfulness": _mock_metric(0.1),
            "answer_relevance": _mock_metric(0.2),
            "context_support": _mock_metric(0.9),
            "answerability": _mock_metric(0.9),
            "self_containment": _mock_metric(0.9),
        },
        "diagnosis": [],
    }
    result = diagnose_failures(state)
    # Should have generation issue, not e2e mismatch (because faithfulness is low)
    diagnosis_str = " ".join(result["diagnosis"])
    assert "Generation issues" in diagnosis_str
    assert "End-to-end mismatch" not in diagnosis_str


def test_diagnose_e2e_mismatch_faithful_unsupported() -> None:
    """Test e2e mismatch: answer is faithful but context doesn't support it."""
    state: EvalState = {
        "question": "",
        "context": "",
        "answer": "",
        "model": "",
        "results": {
            "context_relevance": _mock_metric(0.9),
            "faithfulness": _mock_metric(0.9),  # High: answer is faithful
            "answer_relevance": _mock_metric(0.9),
            "context_support": _mock_metric(0.2),  # Low: context doesn't support it
            "answerability": _mock_metric(0.9),
            "self_containment": _mock_metric(0.9),
        },
        "diagnosis": [],
    }
    result = diagnose_failures(state)
    diagnosis_str = " ".join(result["diagnosis"])
    assert "End-to-end mismatch" in diagnosis_str
