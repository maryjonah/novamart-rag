from sentence_transformers import SentenceTransformer 

from main import load_documents, chunk_documents, load_eval_dataset, generate_embeddings, generate_contextual_embeddings, save_eval_results
from retrieval_evals import evaluate_retrieval, summarize_results


if __name__ == "__main__":
    documents = load_documents("data")
    chunks = chunk_documents(documents)

    model = SentenceTransformer("all-MiniLM-L6-v2")
    dataset = load_eval_dataset("evaluations/dataset.json")

    embedding_strategies = {
        "baseline": generate_embeddings,
        "contextual": generate_contextual_embeddings
    }

    experiments = []

    for strategy, embedding_function in embedding_strategies.items():
        embeddings = embedding_function(chunks, model)

        for top_k in [3, 5]:
            results = evaluate_retrieval(dataset, chunks, embeddings, model, top_k=top_k)
            summary = summarize_results(results)

            experiments.append({
                "embedding_strategy": strategy,
                "summary": summary,
                "details": results
            })

            print(f"\n--- {strategy.upper()} | Top K = {top_k} ---")
            print(summary)
    
    save_eval_results(experiments, "evaluations/retrieval_experiments.json")
