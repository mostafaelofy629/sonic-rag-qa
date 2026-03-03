from __future__ import annotations

from typing import List, Tuple, Dict, Any

from sonic.config import Settings
from sonic.rag.prompting import format_context, build_messages, build_general_messages
from sonic.rag.retriever import should_abstain

try:
    from langchain_community.chat_models import ChatOllama
    from langchain_core.documents import Document
    from langchain_core.messages import HumanMessage, SystemMessage
except Exception:  # pragma: no cover
    ChatOllama = None  # type: ignore
    Document = object  # type: ignore
    HumanMessage = object  # type: ignore
    SystemMessage = object  # type: ignore


def get_llm(settings: Settings):
    if ChatOllama is None:
        raise RuntimeError("Missing dependency: langchain-community (ChatOllama)")
    return ChatOllama(
        base_url=settings.ollama_base_url,
        model=settings.llm_model,
        temperature=0,
    )


def answer_question(
    question: str,
    retrieved: List[Tuple[Document, float]],
    settings: Settings,
) -> Dict[str, Any]:
    if should_abstain(retrieved, settings):
        return {
            "answer": "Not found in the provided documents.",
            "abstained": True,
            "context": format_context(retrieved),
            "mode": "grounded",
        }

    context = format_context(retrieved)
    msgs = build_messages(question, context)

    llm = get_llm(settings)

    # Convert to LangChain messages
    langchain_msgs = []
    for role, content in msgs:
        if role == "system":
            langchain_msgs.append(SystemMessage(content=content))
        else:
            langchain_msgs.append(HumanMessage(content=content))

    resp = llm.invoke(langchain_msgs)
    text = getattr(resp, "content", str(resp))

    return {
        "answer": text,
        "abstained": False,
        "context": context,
        "mode": "grounded",
    }


def answer_general(question: str, settings: Settings) -> Dict[str, Any]:
    """General Q&A: answer without using uploaded documents."""
    llm = get_llm(settings)
    msgs = build_general_messages(question)

    langchain_msgs = []
    for role, content in msgs:
        if role == "system":
            langchain_msgs.append(SystemMessage(content=content))
        else:
            langchain_msgs.append(HumanMessage(content=content))

    resp = llm.invoke(langchain_msgs)
    text = getattr(resp, "content", str(resp))
    return {
        "answer": text,
        "abstained": False,
        "context": "",
        "mode": "general",
    }
