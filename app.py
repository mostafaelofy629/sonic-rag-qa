from __future__ import annotations

import os
from pathlib import Path
import time

import streamlit as st
from dotenv import load_dotenv

from sonic.config import Settings
from sonic.pipeline import build_or_load_index, ask, ask_general, ask_auto


load_dotenv()

st.set_page_config(page_title="Sonic — Document Q&A (Local RAG)", layout="wide")
st.title("Sonic — Document Q&A Assistant (Local RAG)")

settings = Settings()

# Sidebar controls (great for demos + ablation experiments)
with st.sidebar:
    st.header("Settings")
    st.caption("These are read from .env but can be adjusted here for experiments.")

    answer_mode = st.selectbox(
        "Answer mode",
        ["Auto", "Grounded (documents)", "General (LLM only)"],
        index=0,
        help=(
            "Auto: use documents if an index exists; otherwise answer generally. "
            "Grounded: answer ONLY from documents (with citations). "
            "General: answer from model knowledge (no citations)."
        ),
    )
    llm_model = st.text_input("LLM model (Ollama)", value=settings.llm_model)
    embed_model = st.text_input("Embedding model (Ollama)", value=settings.embed_model)
    top_k = st.slider("Top-k retrieved chunks", 2, 12, settings.top_k)
    chunk_size = st.slider("Chunk size (chars)", 400, 2000, settings.chunk_size, step=50)
    chunk_overlap = st.slider("Chunk overlap (chars)", 0, 400, settings.chunk_overlap, step=10)
    use_mmr = st.checkbox("Use MMR (diverse retrieval)", value=settings.use_mmr)
    score_threshold = st.number_input("Abstention threshold (distance)", value=float(settings.score_threshold))

    rebuild = st.button("Rebuild index")

# Apply UI settings (without editing .env)
settings = Settings(
    ollama_base_url=settings.ollama_base_url,
    llm_model=llm_model,
    embed_model=embed_model,
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap,
    top_k=top_k,
    use_mmr=use_mmr,
    score_threshold=score_threshold,
    index_dir=settings.index_dir,
    raw_docs_dir=settings.raw_docs_dir,
)

raw_dir = Path(settings.raw_docs_dir)
raw_dir.mkdir(parents=True, exist_ok=True)

st.subheader("1) Upload documents (PDF/TXT)")
uploaded = st.file_uploader("Upload files", type=["pdf", "txt"], accept_multiple_files=True)

if uploaded:
    for f in uploaded:
        out = raw_dir / f.name
        out.write_bytes(f.getvalue())
    st.success(f"Saved {len(uploaded)} file(s) to {raw_dir}")

st.subheader("2) Build / Load FAISS index")
if "vectorstore" not in st.session_state:
    # Try to load an existing index silently (no error if it doesn't exist yet)
    with st.spinner("Checking for existing index…"):
        st.session_state.vectorstore = build_or_load_index(settings, rebuild=False, allow_empty=True)
        st.session_state.index_ready = st.session_state.vectorstore is not None

if st.session_state.get("index_ready"):
    st.success(f"Index loaded. Docs dir: {raw_dir.resolve()}")
else:
    st.warning("No index found yet. Upload documents and click **Build / Load Index**.")

build_now = st.button("Build / Load Index")
if build_now or rebuild:
    with st.spinner("Building/loading index…"):
        t0 = time.time()
        try:
            st.session_state.vectorstore = build_or_load_index(settings, rebuild=rebuild, allow_empty=False)
            st.session_state.index_ready = st.session_state.vectorstore is not None
            st.info(f"Index ready in {time.time()-t0:.2f}s. Docs dir: {raw_dir.resolve()}")
        except Exception as e:
            st.session_state.index_ready = False
            st.error(f"Index error: {e}")

st.subheader("3) Ask questions")
if "messages" not in st.session_state:
    st.session_state.messages = []

# render chat history
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

question = st.chat_input("Ask a question about your uploaded documents…")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            t0 = time.time()

            if answer_mode == "General (LLM only)":
                result = ask_general(question, settings)
                note = "General mode: answer is not grounded in your documents (no citations)."

            elif answer_mode == "Grounded (documents)":
                if not st.session_state.get("index_ready"):
                    st.error("Index is not ready. Upload docs and build the index first, or switch to General mode.")
                    st.stop()
                result = ask(st.session_state.vectorstore, question, settings)
                note = "Grounded mode: answer uses ONLY retrieved document context (with citations)."

            else:  # Auto
                vs = st.session_state.vectorstore if st.session_state.get("index_ready") else None
                result = ask_auto(vs, question, settings)
                if vs is None:
                    note = "Auto mode: no index found, so Sonic answered using general knowledge."
                elif result.get("abstained"):
                    note = "Auto mode: documents did not support an answer. Switch to General mode if you want a non-document answer."
                else:
                    note = "Auto mode: used document retrieval and answered with citations."

            answer = result["answer"]
            st.markdown(answer)
            st.caption(
                f"Mode: {result.get('mode','?')} | Latency: {time.time()-t0:.2f}s | Abstained: {result.get('abstained', False)}"
            )
            st.info(note)

            # Evidence panel only makes sense when retrieval happened
            if result.get("retrieved"):
                with st.expander("Retrieved evidence (debug / grading-friendly)"):
                    for i, r in enumerate(result["retrieved"], start=1):
                        st.markdown(
                            f"**S{i}** — `{r['source']}` page `{r['page']}` chunk `{r['chunk_id']}` score `{r['score']}`"
                        )
                        st.write(r["preview"])

    st.session_state.messages.append({"role": "assistant", "content": answer})
