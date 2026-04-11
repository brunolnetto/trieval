# API Reference

## `trieval.Evaluator`

The primary entry point. Wraps the full LangGraph evaluation workflow.

```python
from trieval import Evaluator
```

### Constructor

```python
Evaluator(model: str = "openai:gpt-4o-mini")
```

| Parameter | Type  | Description |
|-----------|-------|-------------|
| `model`   | `str` | pydantic-ai model string. Supports any provider (OpenAI, Anthropic, Gemini, etc.) |

### `evaluate()`

```python
async def evaluate(
    question: str,
    context: str | list[str],
    answer: str,
) -> EvaluationResult
```

Runs all 6 metric agents concurrently and returns a complete `EvaluationResult`.

| Parameter  | Type              | Description |
|------------|-------------------|-------------|
| `question` | `str`             | The user's question (Q) |
| `context`  | `str \| list[str]` | Retrieved context — string or list of chunks (C) |
| `answer`   | `str`             | Generated answer (A) |

**Returns** `EvaluationResult`

---

## `trieval.EvaluationResult`

Holds all 6 metric results and exposes composite scores.

```python
from trieval import EvaluationResult
```

### Fields

| Field               | Type           | Metric | Description |
|---------------------|----------------|--------|-------------|
| `context_relevance` | `MetricResult` | C\|Q   | Context relevance to question |
| `faithfulness`      | `MetricResult` | A\|C   | Answer faithfulness to context |
| `answer_relevance`  | `MetricResult` | A\|Q   | Answer relevance to question |
| `context_support`   | `MetricResult` | C\|A   | Context support for the answer |
| `answerability`     | `MetricResult` | Q\|C   | Question answerability from context |
| `self_containment`  | `MetricResult` | Q\|A   | Answer self-containment (no question needed) |

### Computed Properties

| Property            | Type    | Formula         | Description |
|---------------------|---------|-----------------|-------------|
| `retrieval_score`   | `float` | (C\|Q + Q\|C) / 2 | Retrieval pipeline quality |
| `generation_score`  | `float` | (A\|C + A\|Q) / 2 | Generation quality |
| `overall_score`     | `float` | avg of all 6    | Overall RAG system score |

### `diagnose()`

```python
def diagnose(threshold: float = 0.5) -> list[str]
```

Maps low-scoring metrics to human-readable failure categories.

| Condition | Category |
|-----------|----------|
| `retrieval_score < threshold` | `"Retrieval issues: context is not well-matched to the question"` |
| `generation_score < threshold` | `"Generation issues: answer quality is below threshold"` |
| `faithfulness >= threshold` and `context_support < threshold` | `"End-to-end mismatch: answer is faithful but context doesn't fully support it"` |
| `self_containment < threshold` | `"Self-containment issue: answer requires the question for understanding"` |
| No issues found | `"All metrics healthy"` |

Returns a list — multiple failures can be present simultaneously.

---

## `trieval.MetricResult`

Single metric output, returned by all 6 metric agents.

```python
from trieval import MetricResult
```

### Fields

| Field    | Type    | Constraints | Description |
|----------|---------|-------------|-------------|
| `score`  | `float` | `0.0 ≤ score ≤ 1.0` | Metric score |
| `reason` | `str`   |             | LLM explanation for the score |

---

## `trieval.RAGInput`

Input container for the Q/C/A triplet (used internally by `Evaluator`).

```python
from trieval import RAGInput
```

### Fields

| Field      | Type              | Description |
|------------|-------------------|-------------|
| `question` | `str`             | The user's question |
| `context`  | `str \| list[str]` | Retrieved context (chunks joined with `\n\n---\n\n` if list) |
| `answer`   | `str`             | Generated answer |

### `context_text` property

```python
@property
def context_text(self) -> str
```

Normalises `context` to a single string. If `context` is a list, chunks are joined with `\n\n---\n\n`.

---

## Individual Metric Functions

Each metric module exposes a standalone `evaluate()` function for direct use:

```python
from trieval.metrics.context_relevance import evaluate as cr_evaluate
from trieval.metrics.faithfulness import evaluate as f_evaluate
from trieval.metrics.answer_relevance import evaluate as ar_evaluate
from trieval.metrics.context_support import evaluate as cs_evaluate
from trieval.metrics.answerability import evaluate as a_evaluate
from trieval.metrics.self_containment import evaluate as sc_evaluate
```

All share the same signature pattern:

```python
async def evaluate(var1: str, var2: str, *, model: str) -> MetricResult
```

| Metric Module         | `var1`    | `var2`    |
|-----------------------|-----------|-----------|
| `context_relevance`   | context   | question  |
| `faithfulness`        | answer    | context   |
| `answer_relevance`    | answer    | question  |
| `context_support`     | context   | answer    |
| `answerability`       | question  | context   |
| `self_containment`    | question  | answer    |

---

## Supported Models

Any model string supported by [pydantic-ai](https://ai.pydantic.dev/models/) works:

```python
# OpenAI
Evaluator(model="openai:gpt-4o-mini")
Evaluator(model="openai:gpt-4o")

# Anthropic
Evaluator(model="anthropic:claude-3-5-haiku")
Evaluator(model="anthropic:claude-3-7-sonnet")

# Google
Evaluator(model="google-gla:gemini-2.0-flash")
```

Credentials are read from environment variables per provider (e.g. `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`).
