"""Data models for RAG evaluation.

Three variables (Q, C, A) and their 6 pairwise evaluation results.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class RAGInput(BaseModel):
    """The three variables of any RAG system."""

    question: str = Field(description="The user's question (Q)")
    context: str | list[str] = Field(description="Retrieved context chunks (C)")
    answer: str = Field(description="Generated answer (A)")

    @property
    def context_text(self) -> str:
        """Normalize context to a single string."""
        if isinstance(self.context, list):
            return "\n\n---\n\n".join(self.context)
        return self.context


class MetricResult(BaseModel):
    """Result of a single metric evaluation."""

    score: float = Field(ge=0.0, le=1.0, description="Score between 0 and 1")
    reason: str = Field(description="Explanation for the score")


class EvaluationResult(BaseModel):
    """Complete evaluation across all 6 RAG metrics."""

    context_relevance: MetricResult  # C|Q
    faithfulness: MetricResult  # A|C
    answer_relevance: MetricResult  # A|Q
    context_support: MetricResult  # C|A
    answerability: MetricResult  # Q|C
    self_containment: MetricResult  # Q|A

    @property
    def retrieval_score(self) -> float:
        """Average of retrieval-related metrics (C|Q, Q|C)."""
        return (self.context_relevance.score + self.answerability.score) / 2

    @property
    def generation_score(self) -> float:
        """Average of generation-related metrics (A|C, A|Q)."""
        return (self.faithfulness.score + self.answer_relevance.score) / 2

    @property
    def overall_score(self) -> float:
        """Average of all 6 metrics."""
        scores = [
            self.context_relevance.score,
            self.faithfulness.score,
            self.answer_relevance.score,
            self.context_support.score,
            self.answerability.score,
            self.self_containment.score,
        ]
        return sum(scores) / len(scores)

    def diagnose(self, threshold: float = 0.5) -> list[str]:
        """Map failures to retrieval, generation, or end-to-end issues."""
        issues: list[str] = []
        if self.retrieval_score < threshold:
            issues.append("Retrieval issues: context is not well-matched to the question")
        if self.generation_score < threshold:
            issues.append("Generation issues: answer quality is below threshold")
        if self.context_support.score < threshold and self.faithfulness.score >= threshold:
            issues.append(
                "End-to-end mismatch: answer is faithful but context doesn't fully support it"
            )
        if self.self_containment.score < threshold:
            issues.append("Self-containment issue: answer requires the question for understanding")
        if not issues:
            issues.append("All metrics healthy")
        return issues
