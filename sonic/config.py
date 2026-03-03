from __future__ import annotations

from dataclasses import dataclass
import os


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except Exception:
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, str(default)))
    except Exception:
        return default


@dataclass(frozen=True)
class Settings:
    # Ollama
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    # Models
    llm_model: str = os.getenv("SONIC_LLM_MODEL", "llama3")
    embed_model: str = os.getenv("SONIC_EMBED_MODEL", "nomic-embed-text")

    # Chunking
    chunk_size: int = _env_int("SONIC_CHUNK_SIZE", 1000)
    chunk_overlap: int = _env_int("SONIC_CHUNK_OVERLAP", 150)

    # Retrieval
    top_k: int = _env_int("SONIC_TOP_K", 6)
    use_mmr: bool = os.getenv("SONIC_USE_MMR", "1").strip() == "1"

    # Abstention by retrieval score
    # IMPORTANT: FAISS score semantics depend on embedding normalization / distance function.
    # Treat this as a tunable heuristic. Set to -1 to disable.
    score_threshold: float = _env_float("SONIC_SCORE_THRESHOLD", 0.85)

    # Storage
    index_dir: str = os.getenv("SONIC_INDEX_DIR", "data/faiss_index")
    raw_docs_dir: str = os.getenv("SONIC_RAW_DOCS_DIR", "data/raw_docs")
