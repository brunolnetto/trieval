import asyncio
import time

from trieval import Evaluator


async def main() -> None:
    evaluator = Evaluator(model="openai:gpt-4o-mini")

    t0 = time.perf_counter()
    result = await evaluator.evaluate(
        question="What is photosynthesis?",
        context="Photosynthesis is the process by which green plants and certain "
        "other organisms transform light energy into chemical energy.",
        answer="Photosynthesis is how plants convert sunlight into food.",
    )
    elapsed = time.perf_counter() - t0

    print(f"Evaluation time: {elapsed:.2f}s")
    print(f"Overall score:    {result.overall_score:.2f}")
    print(f"Retrieval score:  {result.retrieval_score:.2f}")
    print(f"Generation score: {result.generation_score:.2f}")
    print()
    for name in [
        "context_relevance",
        "faithfulness",
        "answer_relevance",
        "context_support",
        "answerability",
        "self_containment",
    ]:
        metric = getattr(result, name)
        print(f"  {name}: {metric.score:.2f} — {metric.reason}")
    print()
    for issue in result.diagnose():
        print(f"  → {issue}")


if __name__ == "__main__":
    asyncio.run(main())
