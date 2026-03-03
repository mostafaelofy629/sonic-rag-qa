from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any, Tuple

from sonic.config import Settings
from sonic.ingestion.loaders import load_documents
from sonic.ingestion.chunking import chunk_documents
from sonic.index.faiss_store import build_faiss_index, load_faiss_index
from sonic.rag.retriever import retrieve_with_scores
from sonic.rag.generator import answer_question, answer_general


def build_or_load_index(settings: Settings, rebuild: bool = False, allow_empty: bool = True):
    if not rebuild:
        vs = load_faiss_index(settings)
        if vs is not None:
            return vs

    raw_dir = Path(settings.raw_docs_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = [p for p in raw_dir.glob("**/*") if p.is_file()]
    docs = load_documents(paths)
    if not docs:
        if allow_empty:
            return None
        raise ValueError(f"No supported documents found in {raw_dir.resolve()}")

    chunks = chunk_documents(docs, settings)
    return build_faiss_index(chunks, settings)


def ask(vs, question: str, settings: Settings) -> Dict[str, Any]:
    retrieved = retrieve_with_scores(vs, question, settings)
    result = answer_question(question, retrieved, settings)
    result["retrieved"] = [
        {
            "source": d.metadata.get("source"),
            "page": d.metadata.get("page"),
            "chunk_id": d.metadata.get("chunk_id"),
            "score": s,
            "preview": (d.page_content[:220] + "…") if len(d.page_content) > 220 else d.page_content,
        }
        for d, s in retrieved
    ]
    return result


def ask_general(question: str, settings: Settings) -> Dict[str, Any]:
    result = answer_general(question, settings)
    result["retrieved"] = []
    return result


def ask_auto(vs, question: str, settings: Settings) -> Dict[str, Any]:
    """Auto mode:
    - If no index is available -> general answer.
    - If index exists -> grounded retrieval; if weak retrieval -> abstain (no fallback).
    """
    if vs is None:
        return ask_general(question, settings)
    return ask(vs, question, settings)
