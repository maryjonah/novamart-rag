from dotenv import load_dotenv
from openai import OpenAI

from main import load_eval_dataset, save_eval_results
from citation_evals import evaluate_citation_results, summarize_citation_results
from faithfulness_evals import evaluate_faithfulness_results, summarize_faithfulness_results
from generation_evals import evaluate_abstention_results, summarize_abstention_results, evaluate_correctness_results, summarize_correctness_results
from relevance_evals import evaluate_relevance_results, summarize_relevance_results 
from retrieval_evals import evaluate_saved_retrieval_results, summarize_results


def run_all_evals(generation_results: list[dict], client: OpenAI | None=None) -> dict:

    retrieval_results = evaluate_saved_retrieval_results(generation_results)
    abstention_results = evaluate_abstention_results(generation_results)
    citation_results = evaluate_citation_results(generation_results)

    summary = {
        "retrieval": summarize_results(retrieval_results),
        "abstention": summarize_abstention_results(abstention_results),
        "citation": summarize_citation_results(citation_results)
    }

    details = {
        "retrieval": retrieval_results,
        "abstention": abstention_results,
        "citation": citation_results   
    }

    # LLM-based Evaluations

    if client is not None:
        correctness_results = evaluate_correctness_results(generation_results, client)
        faithfulness_results = evaluate_faithfulness_results(generation_results, client, prompt_version="v1")
        relevance_results = evaluate_relevance_results(generation_results, client)

        summary.update({
            "correctness": summarize_correctness_results(correctness_results),
            "faithfulness": summarize_faithfulness_results(faithfulness_results),
            "relevance": summarize_relevance_results(relevance_results)
        })

        details.update({
            "correctness": correctness_results,
            "faithfulness": faithfulness_results,
            "relevance": relevance_results 
        })

    return {
        "summary": summary,
        "details": details 
    }


if __name__ == "__main__":
    load_dotenv()
    client = OpenAI()

    top_k = 5

    generation_results = load_eval_dataset(f"evaluations/generation_results_contextual_k{top_k}.json")

    report = run_all_evals(generation_results, client=client)

    for metric, summary in report["summary"].items():
        print(f"\n--- {metric.upper()} ---")
        print(summary)

    output_path = (f"evaluations/evaluation_report_contextual_k{top_k}.json")
    
    save_eval_results(report, output_path)

    print(f"\nReport saved to: {output_path}")
