"""Tests for trieval.models."""

from trieval.models import EvaluationResult, MetricResult, RAGInput


def test_rag_input_string_context() -> None:
    inp = RAGInput(question="Q?", context="some context", answer="A.")
    assert inp.context_text == "some context"


def test_rag_input_list_context() -> None:
    inp = RAGInput(question="Q?", context=["chunk 1", "chunk 2"], answer="A.")
    assert "chunk 1" in inp.context_text
    assert "chunk 2" in inp.context_text
    assert "---" in inp.context_text


def _make_result(**overrides: float) -> EvaluationResult:
    defaults = {
        "context_relevance": 0.9,
        "faithfulness": 0.8,
        "answer_relevance": 0.85,
        "context_support": 0.7,
        "answerability": 0.75,
        "self_containment": 0.6,
    }
    defaults.update(overrides)
    return EvaluationResult(
        **{k: MetricResult(score=v, reason="test") for k, v in defaults.items()}
    )


def test_retrieval_score() -> None:
    result = _make_result(context_relevance=0.8, answerability=0.6)
    assert result.retrieval_score == 0.7


def test_generation_score() -> None:
    result = _make_result(faithfulness=0.9, answer_relevance=0.7)
    assert result.generation_score == 0.8


def test_overall_score() -> None:
    result = _make_result(
        context_relevance=0.6,
        faithfulness=0.6,
        answer_relevance=0.6,
        context_support=0.6,
        answerability=0.6,
        self_containment=0.6,
    )
    assert result.overall_score == 0.6


def test_diagnose_healthy() -> None:
    result = _make_result()
    diagnosis = result.diagnose(threshold=0.5)
    assert diagnosis == ["All metrics healthy"]


def test_diagnose_retrieval_issues() -> None:
    result = _make_result(context_relevance=0.2, answerability=0.3)
    diagnosis = result.diagnose(threshold=0.5)
    assert any("Retrieval issues" in d for d in diagnosis)


def test_diagnose_generation_issues() -> None:
    result = _make_result(faithfulness=0.1, answer_relevance=0.2)
    diagnosis = result.diagnose(threshold=0.5)
    assert any("Generation issues" in d for d in diagnosis)


def test_diagnose_e2e_mismatch() -> None:
    result = _make_result(faithfulness=0.8, context_support=0.3)
    diagnosis = result.diagnose(threshold=0.5)
    assert any("End-to-end mismatch" in d for d in diagnosis)


def test_diagnose_self_containment() -> None:
    result = _make_result(self_containment=0.2)
    diagnosis = result.diagnose(threshold=0.5)
    assert any("Self-containment" in d for d in diagnosis)


def test_metric_result_validation() -> None:
    m = MetricResult(score=0.5, reason="okay")
    assert m.score == 0.5
    assert m.reason == "okay"
