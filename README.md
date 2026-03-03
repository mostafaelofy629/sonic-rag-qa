# Sonic — Document Question & Answer Assistant (Local RAG)

A privacy-first **Retrieval-Augmented Generation (RAG)** Q&A assistant that answers questions grounded in **your uploaded PDFs/TXT**, using:
- **Ollama** (local LLM inference)
- **LangChain** (RAG orchestration)
- **FAISS** (vector similarity search)

## 1) Prerequisites

### A) Install Ollama
Install Ollama for your OS from the official site.

### B) Pull required models
Recommended defaults (fully local):

```bash
ollama pull llama3
ollama pull nomic-embed-text
```

If you want higher quality and you have a strong GPU, try:
```bash
ollama pull mixtral
```

## 2) Setup (Python)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## 3) Run the app

```bash
streamlit run app.py
```

## 4) How it works (high level)

1. Upload PDFs/TXT in the UI
2. The app extracts text (page-by-page for PDF)
3. It chunks text, creates embeddings, and builds a FAISS index on disk
4. For each question: it retrieves top-k relevant chunks and asks the LLM to answer **only** using that context
5. It returns an answer with citations + shows retrieved evidence in the UI

## 5) Configuration

Copy `.env.example` to `.env` and edit values if needed.

## 6) Evaluation

Create an evaluation set in `eval/eval_set.json` and run:

```bash
python scripts/run_eval.py
```

This will output a CSV under `eval/results.csv`.

## 7) Common troubleshooting

- If Ollama is not running: open a terminal and run `ollama serve`
- If retrieval is weak: increase `SONIC_TOP_K`, reduce `SONIC_CHUNK_SIZE`, or switch to a better embedding model
- If the model hallucinates: set `temperature=0`, enforce citations, and raise abstention strictness

