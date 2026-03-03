from __future__ import annotations

from typing import List

from sonic.config import Settings

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_core.documents import Document
except Exception:  # pragma: no cover
    RecursiveCharacterTextSplitter = None  # type: ignore
    Document = object  # type: ignore


def chunk_documents(docs: List[Document], settings: Settings) -> List[Document]:
    if RecursiveCharacterTextSplitter is None:
        raise RuntimeError("Missing dependency: langchain-text-splitters")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    # Add a stable chunk id (useful for citations/debugging)
    for i, d in enumerate(chunks):
        d.metadata = dict(d.metadata)  # ensure mutable
        d.metadata["chunk_id"] = i

    return chunks
