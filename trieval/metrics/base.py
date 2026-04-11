"""Base utilities for metric agents."""

from __future__ import annotations

from pydantic_ai import Agent

from trieval.models import MetricResult


def create_metric_agent(system_prompt: str) -> Agent[None, MetricResult]:
    """Create a pydantic-ai agent for a single evaluation metric."""
    return Agent(
        output_type=MetricResult,
        system_prompt=system_prompt,
    )
