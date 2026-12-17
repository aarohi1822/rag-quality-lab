"""Answer a question from retrieved passages, or say "I don't know".

    python -m rag.answer "When did the AI Act enter into force?"
"""

from __future__ import annotations

import re
import sys

TOP_K = 3  # passages given to the LLM (same as RAGNova)
IDK = "I don't know."

ANSWER_PROMPT = """You answer questions using ONLY the context passages below.
Rules:
- Use only facts stated in the passages. Do not use outside knowledge.
- If the passages do not contain the answer, reply exactly: I don't know.
- Answer in 1-3 short sentences.

Context:
{context}

Question: {question}
Answer:"""

_IDK_PATTERNS = [
    r"\bi don'?t know\b", r"\bi do not know\b", r"\bnot (?:mentioned|stated|provided|specified|included)\b",
    r"\b(?:passages?|context) (?:does|do) not (?:contain|mention|provide|say|specify)\b",
    r"\bno information\b", r"\bcannot (?:be )?(?:answer|determine)",
]


def format_context(passages: list[dict]) -> str:
    return "\n\n".join(f"[{i}] ({p['title']}) {p['text']}" for i, p in enumerate(passages, start=1))


def build_prompt(question: str, passages: list[dict]) -> str:
    return ANSWER_PROMPT.format(context=format_context(passages), question=question)


def is_abstention(answer: str) -> bool:
    """True if the answer declines to answer ("I don't know", "the context does not mention ...")."""
    text = answer.lower().replace("’", "'")
    return any(re.search(p, text) for p in _IDK_PATTERNS)


def answer(question: str, passages: list[dict], llm) -> str:
    return llm.complete(build_prompt(question, passages), max_tokens=200)


if __name__ == "__main__":
    from rag.corpus import load_passages
    from rag.llm import GroqLLM
    from rag.retrieve import Retriever

    question = " ".join(sys.argv[1:]) or "When did the AI Act enter into force?"
    passages = load_passages()
    by_id = {p["id"]: p for p in passages}
    hits = [by_id[i] for i in Retriever(passages).search(question, TOP_K)]
    print(format_context(hits), "\n")
    print("ANSWER:", answer(question, hits, GroqLLM()))
