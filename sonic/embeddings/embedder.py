from __future__ import annotations

from sonic.config import Settings

try:
    from langchain_community.embeddings import OllamaEmbeddings
except Exception:  # pragma: no cover
    OllamaEmbeddings = None  # type: ignore


def get_embedding(settings: Settings):
    if OllamaEmbeddings is None:
        raise RuntimeError("Missing dependency: langchain-community (OllamaEmbeddings)")
    return OllamaEmbeddings(base_url=settings.ollama_base_url, model=settings.embed_model)
