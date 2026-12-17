"""Generate an answer for every eval question with the full pipeline.

    python -m eval.generate

Pipeline: hybrid + cross-encoder rerank -> top 3 passages -> gpt-oss-20b on Groq.
Writes results/answers.jsonl with, per question: the 3 passages used, the answer,
whether it abstained ("I don't know"), and whether a gold passage was in the context.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.eval_set import load_eval_set, resolve  # noqa: E402
from rag.answer import TOP_K, answer, is_abstention  # noqa: E402
from rag.corpus import load_passages  # noqa: E402
from rag.llm import GroqLLM  # noqa: E402
from rag.retrieve import Retriever  # noqa: E402

OUT = ROOT / "results" / "answers.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    passages = load_passages()
    by_id = {p["id"]: p for p in passages}
    questions = resolve(load_eval_set(), passages)
    retriever = Retriever(passages, device=args.device)
    llm = GroqLLM()

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        for i, q in enumerate(questions, start=1):
            ids = retriever.search(q["question"], TOP_K, "hybrid_rerank")
            context = [by_id[pid] for pid in ids]
            text = answer(q["question"], context, llm)
            gold = set(q["gold_ids"])
            row = {
                "qid": q["qid"], "type": q["type"], "question": q["question"],
                "gold_answer": q["gold_answer"], "gold_ids": q["gold_ids"],
                "context_ids": ids, "context": [{"id": p["id"], "title": p["title"], "text": p["text"]}
                                                for p in context],
                "answer": text, "abstained": is_abstention(text),
                "gold_in_context": bool(gold & set(ids)),
                "all_groups_in_context": all(set(g) & set(ids) for g in q["gold_groups"]) if q["gold_groups"] else False,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(questions)}] {q['qid']} {'IDK ' if row['abstained'] else ''}{text[:70]!r}")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
