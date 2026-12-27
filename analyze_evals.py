import json
from main import save_eval_results


def collect_failed_cases(report: dict) -> list[dict]:
    failed_cases = {}

    checks = {
        "retrieval": ["recall"],
        "abstention": ["abstention_score"],
        "correctness": ["correctness_score"],
        "faithfulness": ["faithfulness_score"],
        "relevance": ["relevance_score"],
        "citation": [
            "citation_presence", "citation_validity", "citation_recall"
        ]
    }

    for section, metrics in checks.items():

        # Allow reports containing only deterministic evaluations.
        if section not in report["details"]:
            continue 

        for result in report["details"][section]:
            for metric in metrics:
                score = result[metric]

                if score is None or score >= 1:
                    continue

                case_id = result["id"]

                if case_id not in failed_cases:
                    failed_cases[case_id] = {
                        "id": case_id,
                        "question": result["question"],
                        "failures": []
                    }

                failed_cases[case_id]["failures"].append({
                    "evaluator": section,
                    "metric": metric,
                    "score": score
                })
    
    return list(failed_cases.values())


def print_unsupported_claims(resport: dict) -> None:

    for result in resport["details"].get("faithfulness", []):
        if result["unsupported_claims"] == 0:
            continue

        print(f"\nID: {result['id']}")
        print(f"Question: {result['question']}")
        print(f"Answer: {result['generated_answer']}")

        for claim in result['claim_results']:
            if claim["score"] == 0:
                print(f"Unsupported claim: {claim['claim']}")
                print(f"Reason: {claim['reason']}")

        print("\nRetrieved context:")

        for chunk in result["retrieved_chunks"]:
            print(chunk["chunk_id"], chunk["content"])

        print("-" * 50)


if __name__ == "__main__":
    
    with open("evaluations/evaluation_report_contextual_k5.json", encoding="utf-8") as file:
        report = json.load(file)

    v1_results = report["details"]["faithfulness"]
    save_eval_results(v1_results, "evaluations/faithfulness_results_v1.json")

    prompt_versions = {result["prompt_version"] for result in v1_results}

    print(f"Total cases: {len(v1_results)}")
    print(f"Prompt versions: {prompt_versions}")

    failed_cases = collect_failed_cases(report)

    print("\n--- EVALUATION FAILURE ANALYSIS ---")
    print(f"Total flagged cases: {len(failed_cases)}")

    for case in failed_cases:
        print(f"\nID: {case['id']}")
        print(f"Question: {case['question']}")

        for failure in case['failures']:
            print(failure)

        print("-" * 50)

    print("\n--- UNSUPPORTED CLAIM ANALYSIS ---")

    print_unsupported_claims(report)