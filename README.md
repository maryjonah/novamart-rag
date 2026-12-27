# NovaMart - AI Customer Support Assistant

## 1. Project Overview
NovaMart is an AI-powered customer support assistant that uses Retrieval-Augmented Generation (RAG) to retrieve relevant information about refund, return, and shipping policies of a fictional retail company.

A big part of the project is building a custom evaluation framework which is supported by manually curated 20 customer questions which assess 6 parts of the system's performance:

- Deterministic evaluation:
    - **Retrieval quality**: is the system able to get information from the fed documents to answer user's questions.
    - **Abstention accuracy**: can the system decide when to answer a question and when not to when there is no source to back its response
    - **Quality of citation**: do response reference expected parts of the policy.

- LLM-as-a-judge evaluation
    - **Correctness**: Compared to an expected answer is the generated response correct.
    - **Faithfulness**: Are the claims in the generated response in agreement with the retrieved information the agent believes should respond to the question.
    - **Relevance**: Does the answer address the user's question?

## 2. How It Works
The application follows 6 steps:
1. **Document Loading**: The refund, return, and shipping policies are loaded
2. **Chunking**: Across all the documents, they are split into smaller pieces with unique identifiers and also mapped to their source file.
3. **Generating embeddings**: The split details are converted to numerical embeddings using ```all-MiniLM-L6-v2``` model. Two embedding strategies were implemented: baseline and contextualised (where the source document was added to the content before generating embedding)
4. **Retrieval**: User's question is also embedded with the same model and using cosine similarity extract relevant chunks that answers the question.
5. **Constructing prompt**: Combining user's question, retrieved chunks, and a system instruction, they are combined into a prompt.
6. **Generating an answer**: Using ```gpt-4.1-mini``` model, the prompt is passed to it and a response to the user's question with reference to parts of policies or information about its inability to respond is returned.

## 3. How I Evaluated It
A manually curated evaluation dataset: [dataset.json](evaluations/dataset.json) which contains 20 questions spanning 5 categories: _direct, paraphrased, multi-chunk, boundary_ and _unanswerable_

For each question, it contains fields for _question, expected response, category, whether is can be answered based on documents fed(answerable), and the part of the document that answers to the created question(expected chunk id)_

## 4. Results and Improvements
- Contextual embeddings resulted in better application performance compared to baseline embedding.
- Also returning higher number (5 rather than 3) of similar chunks that responds to the question resulted in the folllowing:
    - Retrieval recall increasing to 100%
    - More agent generated responses correctly matched the response that was manually included for a question (from 85% to 95%)
    - For all questions that should have a response, all the responses were relevant to the question without any deviation (from 93.33% to 100%)
    - Increasing the number of expected chunks showed both relevant and irrelvant chunks hence retrieval precision fell 
    (from 41.67% to 26.25%)
- Check [evaluations](evaluations) folder for detailed evaluation results.

## 5. Limitations and Lessons Learned
**Limitations**
- Evaluation dataset is made up of 20 questions and 3 policy documents
- There is no separate test dataset
- Evaluation scores and LLM-generated responses may vary between runs

**Lessons Learned**
- Retrieving more can improve answer correctness but irrelevant information can keep into it as it wants to meet the value.
- Evaluation judges should also be "evaluated" by humans as they can also make mistakes

## 6. Getting Started
**Prerequisite**
- OpenAI API key
- HuggingFace token

**Setup (assumes Linux operating system)**
```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Create .env file and provide API keys to the variables below

```
OPENAI_API_KEY=api_key_here
HF_TOKEN=hugging_face_token_here
```

**Running Evaluations**
Preferably in this order to better understand how they relate with each other.
Also, generated results are available in the evaluations directory and can be inspected without making API calls (when no API Key is provided).
```
python run_retrieval_evals.py
       run_generation_evals.py
       run_judge_calibration.py
       run_all_evals.py
       analyze_evals.py
       run_faithfulness_comparison.py
```
