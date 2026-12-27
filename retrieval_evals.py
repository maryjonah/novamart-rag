import numpy as np
from sentence_transformers import SentenceTransformer
from statistics import mean

from main import retrieve_chunks, extract_chunk_ids


def precision_at_k(expected_chunk_ids: list[str], retrieved_chunk_ids: list[str]) -> float:

    if not retrieved_chunk_ids:
        return 0.0
    
    set_expected_chunk_ids = set(expected_chunk_ids)
    set_retrieved_chunk_ids = set(retrieved_chunk_ids)

    matches = set_expected_chunk_ids & set_retrieved_chunk_ids

    return len(matches) / len(set_retrieved_chunk_ids)

def recall_at_k(expected_chunk_ids: list[str], retrieved_chunk_ids: list[str]) -> float:

    if not expected_chunk_ids:
        return 0.0

    set_expected_chunk_ids = set(expected_chunk_ids)
    set_retrieved_chunk_ids = set(retrieved_chunk_ids)

    matches = set_expected_chunk_ids.intersection(set_retrieved_chunk_ids)

    return len(matches) / len(set_expected_chunk_ids)

def hit_at_k(expected_chunk_ids: list[str], retrieved_chunk_ids: list[str]) -> int:

    set_expected_chunk_ids = set(expected_chunk_ids)
    set_retrieved_chunk_ids = set(retrieved_chunk_ids)

    matches = set_expected_chunk_ids & set_retrieved_chunk_ids

    return 1 if matches else 0

def reciprocal_rank(expected_chunk_ids: list[str], retrieved_chunk_ids: list[str]) -> float:
    set_expected_chunk_ids = set(expected_chunk_ids)

    for idx, chunk in enumerate(retrieved_chunk_ids, start=1):
        if chunk in set_expected_chunk_ids:
            return 1/idx 
    return 0.0

def evaluate_retrieval(dataset: list[dict], chunks: list[dict], embeddings: np.ndarray, model: SentenceTransformer, top_k: int=3) -> list[dict]:
    eval_results = []

    for case in dataset:
        if not case["answerable"]:
            continue

        question = case["question"]
        expected_chunk_ids = case["expected_chunk_ids"]

        retrieved_chunks = retrieve_chunks(question, chunks, embeddings, model, top_k=top_k)
        retrieved_chunk_ids = extract_chunk_ids(retrieved_chunks)

        precision_score = precision_at_k(expected_chunk_ids, retrieved_chunk_ids)
        recall_score = recall_at_k(expected_chunk_ids, retrieved_chunk_ids)
        hit_score = hit_at_k(expected_chunk_ids, retrieved_chunk_ids)
        reciprocal_score = reciprocal_rank(expected_chunk_ids, retrieved_chunk_ids)

        eval_results.append({
            "id": case["id"],
            "question": question,
            "category": case["category"],
            "top_k": top_k,
            "expected_chunk_ids": expected_chunk_ids,
            "retrieved_chunk_ids": retrieved_chunk_ids,
            "precision": precision_score,
            "recall": recall_score,
            "hit": hit_score,
            "reciprocal_rank": reciprocal_score
        })

    return eval_results

def evaluate_saved_retrieval_results(results: list[dict]) -> list[dict]:
    retrieval_results = []

    for result in results:
        if not result["answerable"]:
            continue

        expected = result["expected_chunk_ids"]
        retrieved = result["retrieved_chunk_ids"]

        retrieval_results.append({
            **result,
            "precision": precision_at_k(expected, retrieved),
            "recall": recall_at_k(expected, retrieved),
            "hit": hit_at_k(expected, retrieved),
            "reciprocal_rank": reciprocal_rank(expected, retrieved)
        })

    return retrieval_results

def summarize_results(results: list[dict]) -> dict:
    
    precision_scores = mean([result["precision"] for result in results])
    recall_scores = mean([result["recall"] for result in results])
    hit_rate = mean([result["hit"] for result in results])
    mrr = mean([result["reciprocal_rank"] for result in results])

    return {
        "top_k": results[0]["top_k"],
        "evaluated_cases": len(results),
        "mean_precision": precision_scores,
        "mean_recall": recall_scores,
        "hit_rate": hit_rate,
        "mrr": mrr
    }


if __name__ == "__main__":
    import math 

    # Precision at k
    assert math.isclose(precision_at_k(["A", "B", "C"], ["A", "B", "D"]), 2/3)
    
    assert precision_at_k(["A", "B", "C"], ["A", "B", "C"]) == 1.0
    assert precision_at_k(["A", "B"], ["C", "D"]) == 0.0
    assert precision_at_k(["A"], ["A", "B", "C", "D"]) == 0.25
    assert precision_at_k(["A", "B"], []) == 0.0
    assert precision_at_k(["A", "B", "C"], ["A"]) == 1.0
    
    print("All precision tests passed")


    # Recall at k
    assert math.isclose(recall_at_k(["A", "B", "C"], ["A", "B"]), 2/3)

    assert recall_at_k(["A", "B", "C"], ["A", "B", "C"]) == 1.0
    assert recall_at_k(["A", "B"], ["C", "D"]) == 0.0
    assert recall_at_k(["A"], ["A", "B", "C", "D"]) == 1.0
    assert recall_at_k(["A", "B"], []) == 0.0
    assert recall_at_k(["A", "B", "C", "D"], ["A"]) == 0.25
    assert recall_at_k([], ["A", "B"]) == 0.0

    print("All recall tests passed.")


    # Hit 
    assert hit_at_k(["A", "B", "C"], ["A", "B", "C"]) == 1
    assert hit_at_k(["A", "B", "C"], ["A"]) == 1
    assert hit_at_k(["A", "B", "C"], ["D", "E", "A"]) == 1
    assert hit_at_k(["A", "B"], ["C", "D"]) == 0
    assert hit_at_k(["A", "B"], []) == 0
    assert hit_at_k([], ["A", "B"]) == 0

    print("All hit tests passed.")


    # Reciprocal_rank

    assert reciprocal_rank(["A"], ["A", "B", "C"]) == 1.0
    assert reciprocal_rank(["A"], ["B", "A", "C"]) == 0.5

    assert math.isclose(reciprocal_rank(["A"], ["B", "C", "A"]), 1 / 3)

    assert reciprocal_rank(["A", "B"], ["C", "B", "A"]) == 0.5
    assert reciprocal_rank(["A", "B"], ["C", "D"]) == 0.0
    assert reciprocal_rank(["A", "B"], []) == 0.0
    assert reciprocal_rank([], ["A", "B"]) == 0.0

    print("All reciprocal rank tests passed.")
