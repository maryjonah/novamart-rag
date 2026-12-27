import re 
from statistics import mean

from main import load_eval_dataset
from generation_evals import is_abstention

def extract_cited_chunk_ids(generated_answer: str) -> list[str]:
    groups = re.findall(r"\[[^]]+\]|\([^)]+\)", generated_answer)
    matches = re.findall(r'\b[A-Za-z][A-Za-z0-9_]*_\d+\b', " ".join(groups))

    return list(dict.fromkeys(matches))


def citation_presence(cited_chunk_ids: list[str]) -> int:
    return int(bool(cited_chunk_ids))


def citation_validity(cited_chunk_ids: list[str], retrieved_chunk_ids: list[str]) -> float | None:
    cited_ids = set(cited_chunk_ids)
    retrieved_ids = set(retrieved_chunk_ids)

    if not cited_chunk_ids:
        return None 
    
    return len(cited_ids & retrieved_ids) / len(cited_ids)


def citation_recall(expected_chunk_ids: list[str], cited_chunk_ids: list[str]) -> float | None:
    expected_ids = set(expected_chunk_ids)
    cited_ids = set(cited_chunk_ids)

    if not expected_ids:
        return None 

    return len(expected_ids & cited_ids) / len(expected_ids)


def evaluate_citation_results(results: list[dict]) -> list[dict]:
    citation_results = []

    for result in results:
        generated_answer = result["generated_answer"]
        cited_ids = extract_cited_chunk_ids(generated_answer)

        if is_abstention(generated_answer):
            presence_score = None 
            validity_score = None
        else:
            presence_score = citation_presence(cited_ids)
            
            validity_score = citation_validity(cited_ids, result["retrieved_chunk_ids"])

        recall_score = citation_recall(result["expected_chunk_ids"], cited_ids)

        citation_results.append({
            **result,
            "cited_chunk_ids": cited_ids,
            "citation_presence": presence_score,
            "citation_validity": validity_score,
            "citation_recall": recall_score
        })
    return citation_results


def summarize_citation_results(results: list[dict]) -> dict:
    presence_scores = [result["citation_presence"] for result in results if result["citation_presence"] is not None]
    validity_scores = [result["citation_validity"] for result in results if result["citation_validity"] is not None]
    recall_scores = [result["citation_recall"] for result in results if result["citation_recall"] is not None]

    total_cases = len(results)
    presence_evaluated_cases = len(presence_scores)
    validity_evaluated_cases = len(validity_scores)
    recall_evaluated_cases = len(recall_scores)

    mean_citation_presence = mean(presence_scores) if presence_scores else None
    mean_citation_validity = mean(validity_scores) if validity_scores else None 
    mean_citation_recall = mean(recall_scores) if recall_scores else None

    return {
        "total_cases": total_cases,
        "presence_evaluated_cases": presence_evaluated_cases,
        "validity_evaluated_cases": validity_evaluated_cases,
        "recall_evaluated_cases": recall_evaluated_cases,
        "mean_citation_presence": mean_citation_presence,
        "mean_citation_validity": mean_citation_validity,
        "mean_citation_recall": mean_citation_recall
    }



if __name__ == "__main__":
    generation_results = load_eval_dataset("evaluations/generation_results_baseline.json")

    results = evaluate_citation_results(generation_results)

    assert len(results) == len(generation_results)

    print(summarize_citation_results(results))

    summary = summarize_citation_results([])

    assert summary["total_cases"] == 0
    assert summary["mean_citation_presence"] is None
    assert summary["mean_citation_validity"] is None 
    assert summary["mean_citation_recall"] is None

