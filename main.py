import json
import os 
import numpy as np

from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

load_dotenv()

client = OpenAI()

def load_documents(directory: str) -> list[dict]:
    dir_content = []

    with os.scandir(directory) as entries:
        for dir_entry in entries:
            dict_read_file = {}
            
            if dir_entry.is_file() and dir_entry.name.endswith('.txt'):
                with open(dir_entry.path, encoding="utf-8") as f:
                    dict_read_file['source'] = dir_entry.name
                    dict_read_file['content'] = f.read()

                dir_content.append(dict_read_file)

    return dir_content


def chunk_documents(documents: list[dict]) -> list[dict]:
    chunk_list = []
    

    for doc in documents:
        doc_source = doc['source']
        doc_content_split = doc['content'].split("\n\n")
        num_id = 0

        for split_chunk in doc_content_split: 
            split_chunk = split_chunk.strip()

            if not split_chunk:
                continue

            dir_chunk = {} 
            chunk_id = f"{os.path.splitext(doc_source)[0]}_{num_id+1}"
            dir_chunk['chunk_id'] = chunk_id
            dir_chunk["source"] = doc_source
            dir_chunk["content"] = split_chunk
            num_id += 1

            chunk_list.append(dir_chunk)

    return chunk_list


def generate_embeddings(chunks: list[dict], model: SentenceTransformer) -> np.ndarray:
    list_content = [chunk["content"] for chunk in chunks]
    
    return model.encode(list_content)


def generate_contextual_embeddings(chunks: list[dict], model: SentenceTransformer) -> np.ndarray:
    list_content = []
    
    for chunk in chunks:
        source_name = chunk["source"].removesuffix(".txt").replace("_", " ").capitalize()
        source_content = f"{source_name}\n{chunk['content']}"

        list_content.append(source_content)
    return model.encode(list_content)


def retrieve_chunks(question: str, chunks: list[dict], embeddings: np.ndarray, model: SentenceTransformer, top_k: int=3) -> list[dict]:
    question_embedding = model.encode([question])
    similarities = model.similarity(question_embedding, embeddings)
    similarities = similarities[0].cpu().numpy()

    top_k_indices = np.argsort(similarities)[::-1][:top_k]

    retrieved_chunks = [{**chunks[idx], "score": float(similarities[idx])} for idx in top_k_indices]
    return retrieved_chunks


def build_prompt(question: str, retrieved_chunks: list[dict]) -> str:
    context_list = []

    for chunk in retrieved_chunks:
        chunk_id = chunk['chunk_id']
        chunk_content = chunk['content']

        formatted_chunk = f"[{chunk_id}]\n{chunk_content}"
        context_list.append(formatted_chunk)

    context = "\n\n".join(context_list)

    prompt = f"""
    You are a customer support assistant for NovaMart.

    Instructions:
    - Answer using only the supplied context.
    - Do not invent information.
    - Cite the chunk ID supporting your answer.
    - If the context does not contain enough information, say "I don't have enough information to answer this question."

    Context:
    {context}

    Question:
    {question}
    """

    return prompt.strip() 


def build_prompt_v2(question: str, retrieved_chunks: list[dict]) -> str:
    original_prompt = build_prompt(question, retrieved_chunks)
    additional_instructions = """
    ADDITIONAL POLICY INTERPRETATION INSTRUCTIONS:
    - Apply the supplied policy to the circumstances described in the customer's question.
    - Pay attention to numerical thresholds and eligibility conditions.
    - Interpret "above" as strictly greater than and "at least" as greater than or equal to.
    - If the applicable policy clearly establishes that the customer is ineligible, explain why.
    - Abstain when the available evidence is insufficient.
    """

    return original_prompt + additional_instructions


def generate_answer(prompt: str, client: OpenAI) -> str:
    response = client.responses.create(
        model="gpt-4.1-mini",
        input = prompt 
    )
    return response.output_text


def load_eval_dataset(file_path: str) -> list[dict]:
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_chunk_ids(retrieved_chunks: list[dict]) -> list[str]:
    return [chunk["chunk_id"] for chunk in retrieved_chunks]


def save_eval_results(results: list[dict], file_path: str) -> None:
    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)
 


if __name__ == "__main__":
    load_dotenv()
    client = OpenAI()

    documents = load_documents("data")
    chunks = chunk_documents(documents)

    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = generate_contextual_embeddings(chunks, model)

    question = input("Ask novaMark a question: ")

    retrieved_chunks = retrieve_chunks(question, chunks, embeddings, model, top_k=5)

    prompt = build_prompt(question, retrieved_chunks)
    answer = generate_answer(prompt, client)

    print(answer)