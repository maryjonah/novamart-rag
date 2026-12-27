from dotenv import load_dotenv
from openai import OpenAI

from main import load_eval_dataset, save_eval_results
from faithfulness_evals import verify_claim


def calculate_judge_agreement(expected_scores: list[int], actual_scores: list[int]) -> float:

    if len(expected_scores) != len(actual_scores):
        raise ValueError("Both lists must have the same number of scores.")

    if not expected_scores:
        raise ValueError("Score lists cannot be empty.")

    matching_scores = sum(
        1 for expected, actual in zip(expected_scores, actual_scores) if expected == actual
    )

    return matching_scores / len(expected_scores)


if __name__ == "__main__":
    load_dotenv()
    client = OpenAI()

    dataset = load_eval_dataset("evaluations/faithfulness_calibration.json")

    experiments = []

    for prompt_version in ["v1", "v2"]:
        expected_scores = []
        actual_scores = []
        calibration_results = []

        print(f"\n--- CALIBRATION: {prompt_version.upper()} ---")

        for case in dataset:
            result = verify_claim(case["claim"], case["retrieved_chunks"], client, prompt_version=prompt_version)

            expected_score = case["expected_score"]
            actual_score = result["score"]

            expected_scores.append(expected_score)
            actual_scores.append(actual_score)

            agreed = expected_score == actual_score

            calibration_results.append({
                **case,
                "judge_score": actual_score,
                "judge_reason": result["reason"],
                "agreement": agreed
            })

            print(f"ID: {case['id']}")
            print(f"Category: {case['category']}")
            print(f"Claim: {case['claim']}")
            print(f"Expected score: {expected_score}")
            print(f"Judge score: {actual_score}")
            print(f"Reason: {result['reason']}")
            print(f"Agreement: {agreed}")
            print("-" * 50)

        agreement = calculate_judge_agreement(expected_scores, actual_scores)

        experiments.append({
            "prompt_version": prompt_version,
            "total_cases": len(dataset),
            "judge_agreement": agreement,
            "expected_scores": expected_scores,
            "actual_scores": actual_scores,
            "details": calibration_results
        })

        print(f"Judge agreement: {agreement:.2%}")

    save_eval_results(experiments, "evaluations/faithfulness_calibration_results.json")
