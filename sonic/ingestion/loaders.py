from __future__ import annotations

import os
from pathlib import Path
from typing import List

from pypdf import PdfReader

try:
    # langchain-core (preferred)
    from langchain_core.documents import Document
except Exception:  # pragma: no cover
    # fallback type for static analysis; runtime should install langchain-core
    from dataclasses import dataclass

    @dataclass
    class Document:  # type: ignore
        page_content: str
        metadata: dict


SUPPORTED_EXTS = {".pdf", ".txt"}


def load_pdf(path: str | Path) -> List[Document]:
    path = Path(path)
    reader = PdfReader(str(path))
    docs: List[Document] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.replace("\x00", "").strip()
        if not text:
            continue
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": path.name,
                    "path": str(path),
                    "page": idx,
                    "filetype": "pdf",
                },
            )
        )
    return docs


def load_txt(path: str | Path) -> List[Document]:
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return []
    return [
        Document(
            page_content=text,
            metadata={
                "source": path.name,
                "path": str(path),
                "page": 1,
                "filetype": "txt",
            },
        )
    ]


def load_documents(paths: List[str | Path]) -> List[Document]:
    all_docs: List[Document] = []
    for p in paths:
        p = Path(p)
        if p.suffix.lower() not in SUPPORTED_EXTS:
            continue

        if p.suffix.lower() == ".pdf":
            all_docs.extend(load_pdf(p))
        elif p.suffix.lower() == ".txt":
            all_docs.extend(load_txt(p))

    return all_docs
