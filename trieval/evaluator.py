"""High-level evaluator API.

Wraps the LangGraph evaluation workflow in a simple interface:

    evaluator = Evaluator(model="openai:gpt-4o-mini")
    result = await evaluator.evaluate(
        question="What is photosynthesis?",
        context="Photosynthesis is the process...",
        answer="Plants convert sunlight into energy.",
    )
"""

from __future__ import annotations

from trieval.graph import compile_graph
from trieval.models import EvaluationResult, RAGInput


class Evaluator:
    """RAG evaluation with exactly 6 metrics."""

    def __init__(self, model: str = "openai:gpt-4o-mini") -> None:
        self.model = model
        self._graph = compile_graph()

    async def evaluate(
        self,
        question: str,
        context: str | list[str],
        answer: str,
    ) -> EvaluationResult:
        """Evaluate a RAG triplet (Q, C, A) across all 6 metrics.

        Args:
            question: The user's question.
            context: Retrieved context (string or list of chunks).
            answer: The generated answer.

        Returns:
            EvaluationResult with scores, composite metrics, and diagnosis.
        """
        rag_input = RAGInput(question=question, context=context, answer=answer)

        state = await self._graph.ainvoke({
            "question": rag_input.question,
            "context": rag_input.context_text,
            "answer": rag_input.answer,
            "model": self.model,
            "results": {},
            "diagnosis": [],
        })

        return EvaluationResult(
            context_relevance=state["results"]["context_relevance"],
            faithfulness=state["results"]["faithfulness"],
            answer_relevance=state["results"]["answer_relevance"],
            context_support=state["results"]["context_support"],
            answerability=state["results"]["answerability"],
            self_containment=state["results"]["self_containment"],
        )
