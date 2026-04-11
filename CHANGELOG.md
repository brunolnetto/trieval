# Changelog

All notable changes to this project will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.1.0] - 2026-04-11

### Added

#### Core Library
- `RAGInput` model: normalizes Q/C/A triplet; accepts context as string or list of chunks
- `MetricResult` model: structured score (0.0–1.0) with LLM reason
- `EvaluationResult` model: all 6 metric results with computed composite scores
  - `.retrieval_score` — average of C|Q and Q|C
  - `.generation_score` — average of A|C and A|Q
  - `.overall_score` — average of all 6 metrics
  - `.diagnose(threshold)` — maps low-scoring metrics to failure categories

#### Six Metrics
- **Context Relevance** (`C|Q`) — Is the retrieved context relevant to the question?
- **Faithfulness** (`A|C`) — Does the answer stick to the context?
- **Answer Relevance** (`A|Q`) — Does the answer solve the user's question?
- **Context Support** (`C|A`) — Does the context fully support the answer?
- **Answerability** (`Q|C`) — Can this question be answered with this context?
- **Self-Containment** (`Q|A`) — Can someone understand the question from the answer?

Each metric is a `pydantic-ai` `Agent[None, MetricResult]` with a tailored system prompt.

#### Evaluation Workflow
- LangGraph workflow: `START → evaluate_metrics → diagnose_failures → END`
- `evaluate_metrics` node: runs all 6 pydantic-ai agents concurrently via `asyncio.gather`
- `diagnose_failures` node: categorises failures into retrieval, generation, and end-to-end issues

#### Failure Diagnosis
- **Retrieval issues** — C|Q and Q|C scores below threshold
- **Generation issues** — A|C and A|Q scores below threshold
- **End-to-end mismatch** — answer is faithful (A|C ≥ threshold) but context doesn't support it (C|A < threshold)
- **Self-containment issue** — Q|A score below threshold

#### High-Level API
- `Evaluator(model)` class wrapping the full graph with a single `async evaluate()` method
- Accepts any pydantic-ai model string (e.g. `"openai:gpt-4o-mini"`, `"anthropic:claude-3-5-haiku"`)

#### Test Suite
- 26 tests with **100% statement and branch coverage**
- All metric agents mocked — no live LLM calls required in tests
- `pytest-asyncio` with `asyncio_mode = "auto"` for clean async testing

#### Developer Tooling
- `pyproject.toml` configured with `ruff`, `mypy` (strict), `pytest-cov`
- `uv` dependency groups for isolated dev environment
- GitHub Actions quality-gates workflow: coverage, complexity, file size, lint, types

---

[0.1.0]: https://github.com/brunolnetto/trieval/releases/tag/v0.1.0
