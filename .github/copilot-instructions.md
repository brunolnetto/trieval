# trieval — AI Agent Instructions

## Architecture Overview

This is a **RAG evaluation library** built on two core principles:
1. Every RAG system has exactly 3 variables: **Q** (Question), **C** (Context), **A** (Answer)
2. There are exactly **6 pairwise relationships** between them — and therefore exactly 6 metrics

Built with **pydantic-ai** (LLM-based metric agents) and **LangGraph** (evaluation workflow orchestration).

### Key Components

- **`trieval/models.py`** — Pydantic data models (`RAGInput`, `MetricResult`, `EvaluationResult`)
- **`trieval/metrics/base.py`** — Factory for pydantic-ai metric agents
- **`trieval/metrics/context_relevance.py`** — C|Q: Is the context relevant to the question?
- **`trieval/metrics/faithfulness.py`** — A|C: Does the answer stick to the context?
- **`trieval/metrics/answer_relevance.py`** — A|Q: Does the answer solve the question?
- **`trieval/metrics/context_support.py`** — C|A: Does the context fully support the answer?
- **`trieval/metrics/answerability.py`** — Q|C: Can this question be answered with this context?
- **`trieval/metrics/self_containment.py`** — Q|A: Is the answer understandable without the question?
- **`trieval/graph.py`** — LangGraph workflow: `START → evaluate_metrics → diagnose_failures → END`
- **`trieval/evaluator.py`** — `Evaluator` class: high-level API wrapping the graph

## The 6 Metrics

| # | Metric | Notation | Evaluates |
|---|--------|----------|-----------|
| 1 | Context Relevance | C\|Q | Is the retrieved context relevant to the question? |
| 2 | Faithfulness | A\|C | Does the answer stick to the context? |
| 3 | Answer Relevance | A\|Q | Does the answer solve the user's question? |
| 4 | Context Support | C\|A | Does the context fully support the answer? |
| 5 | Answerability | Q\|C | Can this question be answered with this context? |
| 6 | Self-Containment | Q\|A | Can someone understand the question from the answer? |

### Failure Diagnosis

When a RAG system fails, it maps to one of three categories:
- **Retrieval issues** — C|Q and Q|C scores are low
- **Generation issues** — A|C and A|Q scores are low
- **End-to-end mismatch** — A|C is fine but C|A is low (faithful but unsupported)

## Critical Design Patterns

### 1. Data Flow
```
RAGInput(Q, C, A)
    ↓
Evaluator.evaluate()
    ↓
LangGraph: evaluate_metrics node (runs 6 pydantic-ai agents concurrently)
    ↓
LangGraph: diagnose_failures node (categorizes issues)
    ↓
EvaluationResult (scores + diagnosis)
```

### 2. Metric Agent Pattern
Each metric is a pydantic-ai `Agent[None, MetricResult]` with a tailored system prompt:
```python
from trieval.metrics.base import create_metric_agent

agent = create_metric_agent(SYSTEM_PROMPT)

async def evaluate(var1: str, var2: str, *, model: str) -> MetricResult:
    result = await agent.run(f"Var1: {var1}\n\nVar2: {var2}", model=model)
    return result.data
```

### 3. Evaluator Usage Pattern
```python
from trieval import Evaluator

evaluator = Evaluator(model="openai:gpt-4o-mini")
result = await evaluator.evaluate(
    question="What is photosynthesis?",
    context="Photosynthesis is the process...",
    answer="Plants convert sunlight into energy.",
)
print(result.overall_score)       # 0.0–1.0
print(result.retrieval_score)     # avg of C|Q + Q|C
print(result.generation_score)    # avg of A|C + A|Q
print(result.diagnose())          # ["All metrics healthy"] or failure categories
```

## Development Workflows

### Testing
- **Run tests**: `pytest`
- **With coverage**: `pytest --cov=trieval`
- **File location**: `tests/test_*.py`
- **Async**: Uses `pytest-asyncio` with `asyncio_mode = "auto"`

### Code Quality
- **Linting**: `ruff check`
- **Format**: `ruff format`
- **Type checking**: `mypy trieval/`
- **Coverage target**: 100% statement + branch

## Project-Specific Conventions

### 1. Module Organization
- Flat `trieval/` package with `metrics/` subpackage
- Max 400 lines per module
- Each metric in its own file with consistent interface: `evaluate(var1, var2, *, model) -> MetricResult`
- Tests mirror module structure: `tests/test_*.py`

### 2. Error Handling
```python
ValueError      # Invalid input (empty question, invalid scores)
```

### 3. Commit Scopes
`models`, `metrics`, `graph`, `evaluator`, `tests`, `ci`, `docs`, `deps`

### 4. Data Structures
```python
# MetricResult — single metric output
MetricResult(score=0.85, reason="Context directly addresses the question")

# EvaluationResult — all 6 metrics + computed properties
EvaluationResult(
    context_relevance=MetricResult(...),   # C|Q
    faithfulness=MetricResult(...),        # A|C
    answer_relevance=MetricResult(...),    # A|Q
    context_support=MetricResult(...),     # C|A
    answerability=MetricResult(...),       # Q|C
    self_containment=MetricResult(...),    # Q|A
)

# Computed properties:
.retrieval_score   # (C|Q + Q|C) / 2
.generation_score  # (A|C + A|Q) / 2
.overall_score     # average of all 6
.diagnose()        # list of failure categories
```

## Quality Gate Checklist

Before committing:
- [ ] All tests passing: `pytest -q`
- [ ] Coverage at 100%: `pytest --cov=trieval --cov-branch`
- [ ] No formatting issues: `ruff format trieval/ tests/ --check`
- [ ] No linting issues: `ruff check trieval/ tests/`
- [ ] Type hints pass: `mypy trieval/`
- [ ] All files ≤ 400 lines
- [ ] Commit message follows conventional format

## Related Files

- [Development Policy](../.github/skills/development-policy/SKILL.md) - How to work on this project
- [Quality Gates Workflow](../.github/workflows/quality-gates.yml) - Automated checks
- [PyProject Config](../pyproject.toml) - Tool configurations
