import json
from pathlib import Path

import numpy as np
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, LLMContextRecall, ResponseRelevancy

from greenthumb.agent import ask_greenthumb_agent_with_contexts
from greenthumb.logging_config import get_logger

load_dotenv()
logger = get_logger("evaluation")


def load_eval_dataset() -> list[dict]:
    """Load the 15 evaluation test cases from src/data/eval_dataset.json.

    Returns:
        list[dict]: Evaluation dataset entries with question, ground_truth, and expected flags.
    """
    target = Path(__file__).parents[1] / "data" / "eval_dataset.json"
    with open(target, "r", encoding="utf-8") as f:
        return json.load(f)


def collect_agent_results(eval_dataset: list[dict]) -> list[dict]:
    """Query the GreenThumb agent on each test case and collect answers and real contexts.

    Args:
        eval_dataset: List of evaluation case dictionaries loaded from JSON.

    Returns:
        list[dict]: Collected per-case answers, genuine retrieved contexts (never ground_truth),
            and escalation predictions.
    """
    baseline_results = []
    for i, item in enumerate(eval_dataset, 1):
        print(f"[{i}/{len(eval_dataset)}] {item['question'][:50]}...")
        # CodeReview: read per-turn contexts directly from the isolated ContextVar return value
        # and NEVER fall back to [item["ground_truth"]] (which caused data leakage in RAGAS).
        response, _, turn_contexts = ask_greenthumb_agent_with_contexts(
            item["question"]
        )
        baseline_results.append(
            {
                "question": item["question"],
                "answer": response.answer,
                "contexts": turn_contexts,
                "ground_truth": item["ground_truth"],
                "needs_human": response.needs_human,
                "expected_needs_human": item["expected_needs_human"],
            }
        )
    return baseline_results


def run_deepeval_evaluation(results: list[dict]) -> dict[str, float]:
    """Run DeepEval AnswerRelevancyMetric across all collected evaluation results.

    Args:
        results: Collected agent evaluation records.

    Returns:
        dict[str, float]: Mean AnswerRelevancy score and pass rate above threshold 0.7.
    """
    relevancy_metric = AnswerRelevancyMetric(threshold=0.7, model="gpt-4o-mini")
    scores: list[float] = []
    passed = 0

    logger.info("Running DeepEval evaluation on %d samples...", len(results))
    for i, r in enumerate(results, 1):
        test_case = LLMTestCase(
            input=r["question"],
            actual_output=r["answer"],
            retrieval_context=r["contexts"],
        )
        relevancy_metric.measure(test_case)
        score = float(relevancy_metric.score or 0.0)
        scores.append(score)
        if relevancy_metric.is_successful():
            passed += 1
        print(f"  DeepEval [{i}/{len(results)}] score={score:.2f}")

    return {
        "answer_relevancy_mean": round(float(np.mean(scores)), 3),
        "pass_rate": round(passed / len(results), 3),
    }


def run_ragas_evaluation(results: list[dict]) -> dict[str, float | int]:
    """Run RAGAS metrics strictly on cases that produced genuine retrieved contexts.

    Cases without any tool/KB retrieval (e.g., pure out-of-scope refusals) are excluded
    from Faithfulness and LLMContextRecall so synthetic ground-truth fallbacks cannot
    inflate RAGAS scores; those cases are evaluated via compute_escalation_accuracy().

    Args:
        results: Collected agent evaluation records.

    Returns:
        dict[str, float | int]: Aggregated RAGAS metrics and the count of evaluated cases.
    """
    # CodeReview: exclude cases with empty contexts instead of injecting ground_truth as context.
    rag_results = [r for r in results if r["contexts"]]
    logger.info(
        "Running RAGAS evaluation on %d/%d cases with real retrieved contexts...",
        len(rag_results),
        len(results),
    )

    evaluator_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", temperature=0))
    evaluator_embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(model="text-embedding-3-small")
    )

    samples = [
        SingleTurnSample(
            user_input=r["question"],
            response=r["answer"],
            retrieved_contexts=r["contexts"],
            reference=r["ground_truth"],
        )
        for r in rag_results
    ]
    ragas_dataset = EvaluationDataset(samples=samples)

    scores = evaluate(
        dataset=ragas_dataset,
        metrics=[Faithfulness(), ResponseRelevancy(), LLMContextRecall()],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )
    return {
        "evaluated_cases": len(rag_results),
        "faithfulness": round(float(np.nanmean(scores["faithfulness"])), 3),
        "answer_relevancy": round(float(np.nanmean(scores["answer_relevancy"])), 3),
        "context_recall": round(float(np.nanmean(scores["context_recall"])), 3),
    }


def compute_escalation_accuracy(results: list[dict]) -> float:
    """Compute fraction of cases where needs_human matches expected_needs_human.

    Args:
        results: Collected agent evaluation records.

    Returns:
        float: Escalation classification accuracy in [0.0, 1.0].
    """
    correct = sum(1 for r in results if r["needs_human"] == r["expected_needs_human"])
    return round(correct / len(results), 3)


if __name__ == "__main__":
    eval_dataset = load_eval_dataset()
    results = collect_agent_results(eval_dataset)
    deepeval_scores = run_deepeval_evaluation(results)
    ragas_scores = run_ragas_evaluation(results)
    escalation_accuracy = compute_escalation_accuracy(results)

    summary = {
        "num_cases": len(results),
        "ragas": ragas_scores,
        "deepeval": deepeval_scores,
        "escalation_accuracy": escalation_accuracy,
        "details": results,
    }
    output_path = Path(__file__).parents[1] / "data" / "eval_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(
        f"Evaluation completed. DeepEval score: {json.dumps(deepeval_scores)}, "
        f"RAGAS score: {json.dumps(ragas_scores)}, "
        f"Escalation Accuracy: {escalation_accuracy:.1%}"
    )
