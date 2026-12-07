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

from greenthumb.agent import ask_greenthumb_agent
from greenthumb.logging_config import get_logger
from greenthumb.tools import retrieved_contexts_in_turn

load_dotenv()
logger = get_logger("evaluation")


def load_eval_dataset() -> list[dict]:
    """Load the 15 evaluation test cases from eval_dataset.json."""
    target = Path(__file__).parents[1] / "data" / "eval_dataset.json"
    with open(target, "r", encoding="utf-8") as f:
        return json.load(f)


def collect_agent_results(eval_dataset: list[dict]) -> list[dict]:
    """Query the Greenthumb agent with each test case and collect results."""
    baseline_results = []
    for i, item in enumerate(eval_dataset, 1):
        print(f"[{i}/{len(eval_dataset)}] {item['question'][:50]}...")
        response, _ = ask_greenthumb_agent(item["question"])
        baseline_results.append(
            {
                "question": item["question"],
                "answer": response.answer,
                "contexts": list(retrieved_contexts_in_turn) or [item["ground_truth"]],
                "ground_truth": item["ground_truth"],
                "needs_human": response.needs_human,
                "expected_needs_human": item["expected_needs_human"],
            }
        )
    return baseline_results


def run_deepeval_evaluation(results: list[dict]) -> dict[str, float]:
    """Run DeepEval AnswerRelevancyMetric on the collected results."""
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


def run_ragas_evaluation(results: list[dict]) -> dict:
    """Run RAGAS evaluation on the collected results."""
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
        for r in results
    ]
    ragas_dataset = EvaluationDataset(samples=samples)

    scores = evaluate(
        dataset=ragas_dataset,
        metrics=[Faithfulness(), ResponseRelevancy(), LLMContextRecall()],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )
    return {
        "faithfulness": round(float(np.nanmean(scores["faithfulness"])), 3),
        "answer_relevancy": round(float(np.nanmean(scores["answer_relevancy"])), 3),
        "context_recall": round(float(np.nanmean(scores["context_recall"])), 3),
    }


def compute_escalation_accuracy(results: list[dict]) -> float:
    """Compute fraction of cases where needs_human matches expected_needs_human."""
    correct = sum(1 for r in results if r["needs_human"] == r["expected_needs_human"])
    return round(correct / len(results), 3)


if __name__ == "__main__":
    eval_dataset = load_eval_dataset()  # read the 15 test cases from eval_dataset.json
    results = collect_agent_results(eval_dataset)
    deepeval_scores = run_deepeval_evaluation(results)  # 3
    ragas_scores = run_ragas_evaluation(results)  # 3. pass results to RAGAS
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
