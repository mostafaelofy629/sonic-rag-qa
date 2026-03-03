from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

from sonic.config import Settings

try:
    from langchain_community.vectorstores import FAISS
    from langchain_core.documents import Document
except Exception:  # pragma: no cover
    FAISS = None  # type: ignore
    Document = object  # type: ignore


def build_faiss_index(chunks: List[Document], settings: Settings):
    if FAISS is None:
        raise RuntimeError("Missing dependency: langchain-community (FAISS)")
    embedding = _get_embedding(settings)
    vs = FAISS.from_documents(chunks, embedding)
    Path(settings.index_dir).mkdir(parents=True, exist_ok=True)
    vs.save_local(settings.index_dir)
    return vs


def load_faiss_index(settings: Settings):
    if FAISS is None:
        raise RuntimeError("Missing dependency: langchain-community (FAISS)")
    embedding = _get_embedding(settings)
    index_dir = Path(settings.index_dir)
    if not index_dir.exists():
        return None
    # allow_dangerous_deserialization is required in some LangChain versions for local load.
    # If the directory exists but required index files are missing/corrupt, return None
    # instead of raising and breaking the UI.
    try:
        return FAISS.load_local(settings.index_dir, embedding, allow_dangerous_deserialization=True)
    except Exception:
        return None


def _get_embedding(settings: Settings):
    from sonic.embeddings.embedder import get_embedding
    return get_embedding(settings)
