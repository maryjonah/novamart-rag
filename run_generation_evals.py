from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

from main import load_documents, chunk_documents, generate_contextual_embeddings, load_eval_dataset, save_eval_results
from generation_evals import collect_generation_results


if __name__ == "__main__":
    
    load_dotenv()
    client = OpenAI()

    documents = load_documents("data")
    chunks = chunk_documents(documents)

    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = generate_contextual_embeddings(chunks, model)

    dataset = load_eval_dataset("evaluations/dataset.json")

    top_k = 5

    generation_results = collect_generation_results(dataset, chunks, embeddings, model, client, top_k=top_k)

    output_path = f"evaluations/generation_results_contextual_k{top_k}.json"

    save_eval_results(generation_results, output_path)

    print(f"Total dataset cases: {len(dataset)}")
    print(f"Generated answers: {len(generation_results)}")
    print(f"Results saved to: {output_path}")
    