from dotenv import load_dotenv
from openai import OpenAI 

from main import load_eval_dataset, save_eval_results 

from faithfulness_evals import re_evaluate_faithfulness_results, summarize_faithfulness_results, compare_faithfulness_versions


if __name__ == "__main__":
    load_dotenv()
    client = OpenAI()

    v1_results = load_eval_dataset("evaluations/faithfulness_results_v1.json")
    v3_results = re_evaluate_faithfulness_results(v1_results, client, prompt_version="v3")

    save_eval_results(v3_results, "evaluations/faithfulness_results_v3.json")

    print("\n--- V1 SUMMARY ---")
    print(summarize_faithfulness_results(v1_results))

    print("\n--- V3 SUMMARY ---")
    print(summarize_faithfulness_results(v3_results))

    changes = compare_faithfulness_versions(v1_results, v3_results)

    print(f"\nTotal changed judgements: {len(changes)}")

    for change in changes:
        print(change)
