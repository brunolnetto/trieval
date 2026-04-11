"""Tests for all 6 RAG evaluation metrics."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from trieval.metrics import (
    answer_relevance,
    answerability,
    context_relevance,
    context_support,
    faithfulness,
    self_containment,
)
from trieval.models import MetricResult


@pytest.mark.asyncio
async def test_context_relevance_evaluate() -> None:
    with patch.object(context_relevance, "agent") as mock_agent:
        mock_result = AsyncMock()
        mock_result.output = MetricResult(score=0.9, reason="relevant")
        mock_agent.run = AsyncMock(return_value=mock_result)

        result = await context_relevance.evaluate("Q?", "context text", model="test")

        assert result.score == 0.9
        assert result.reason == "relevant"
        mock_agent.run.assert_called_once()


@pytest.mark.asyncio
async def test_faithfulness_evaluate() -> None:
    with patch.object(faithfulness, "agent") as mock_agent:
        mock_result = AsyncMock()
        mock_result.output = MetricResult(score=0.85, reason="faithful")
        mock_agent.run = AsyncMock(return_value=mock_result)

        result = await faithfulness.evaluate("answer text", "context text", model="test")

        assert result.score == 0.85
        assert result.reason == "faithful"
        mock_agent.run.assert_called_once()


@pytest.mark.asyncio
async def test_answer_relevance_evaluate() -> None:
    with patch.object(answer_relevance, "agent") as mock_agent:
        mock_result = AsyncMock()
        mock_result.output = MetricResult(score=0.95, reason="highly relevant")
        mock_agent.run = AsyncMock(return_value=mock_result)

        result = await answer_relevance.evaluate("answer text", "Q?", model="test")

        assert result.score == 0.95
        assert result.reason == "highly relevant"
        mock_agent.run.assert_called_once()


@pytest.mark.asyncio
async def test_context_support_evaluate() -> None:
    with patch.object(context_support, "agent") as mock_agent:
        mock_result = AsyncMock()
        mock_result.output = MetricResult(score=0.8, reason="supported")
        mock_agent.run = AsyncMock(return_value=mock_result)

        result = await context_support.evaluate("context text", "answer text", model="test")

        assert result.score == 0.8
        assert result.reason == "supported"
        mock_agent.run.assert_called_once()


@pytest.mark.asyncio
async def test_answerability_evaluate() -> None:
    with patch.object(answerability, "agent") as mock_agent:
        mock_result = AsyncMock()
        mock_result.output = MetricResult(score=0.75, reason="answerable")
        mock_agent.run = AsyncMock(return_value=mock_result)

        result = await answerability.evaluate("Q?", "context text", model="test")

        assert result.score == 0.75
        assert result.reason == "answerable"
        mock_agent.run.assert_called_once()


@pytest.mark.asyncio
async def test_self_containment_evaluate() -> None:
    with patch.object(self_containment, "agent") as mock_agent:
        mock_result = AsyncMock()
        mock_result.output = MetricResult(score=0.7, reason="self-contained")
        mock_agent.run = AsyncMock(return_value=mock_result)

        result = await self_containment.evaluate("Q?", "answer text", model="test")

        assert result.score == 0.7
        assert result.reason == "self-contained"
        mock_agent.run.assert_called_once()
