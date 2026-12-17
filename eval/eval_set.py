"""Load data/eval_set.jsonl and resolve each evidence quote to gold passage ids.

Each question stores its gold evidence as exact quotes from the documents, not as
passage ids. A passage is gold if it contains one of the quotes (whitespace and
dash style normalised). Because chunks overlap, a quote can sit in two passages;
both count as gold. This keeps labels valid if the chunk size is changed.

    python -m eval.eval_set           # validate: every quote must be found, unanswerable
                                      # questions are checked for suspicious keyword hits
    python -m eval.eval_set --review  # write data/eval_set_review.md: each question with its
                                      # gold answer and the full gold passage, for checking by hand

Question types:
  single        answer is in one passage
  multi         needs one passage from each of two documents (one quote per document)
  unanswerable  answer is not in the corpus; the right output is "I don't know"
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_PATH = ROOT / "data" / "eval_set.jsonl"

STOPWORDS = set("""a an the of in on at to for from by with under what which who whom when where
why how is are was were be been did does do much many most must may can could than or and
not after before its it their this that these those latest minimum maximum annual per""".split())


def normalise(text: str) -> str:
    text = text.replace("–", "-").replace("—", "-").replace("‑", "-")
    return re.sub(r"\s+", " ", text).strip().lower()


def load_eval_set() -> list[dict]:
    with EVAL_PATH.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def resolve(questions: list[dict], passages: list[dict]) -> list[dict]:
    """Add `gold_ids` (flat list) and `gold_groups` (one id list per quote) to each question.

    Raises ValueError listing every quote that no passage contains.
    """
    norm = [(p["id"], normalise(p["text"])) for p in passages]
    missing = []
    for q in questions:
        groups = []
        for quote in q["evidence"]:
            nq = normalise(quote)
            ids = [pid for pid, text in norm if nq in text]
            if not ids:
                missing.append(f"{q['qid']}: {quote[:70]!r}")
            groups.append(ids)
        q["gold_groups"] = groups
        q["gold_ids"] = sorted({pid for g in groups for pid in g})
    if missing:
        raise ValueError("evidence quotes not found in any passage:\n  " + "\n  ".join(missing))
    return questions


def keyword_hits(question: str, passages: list[dict], min_hits: int = 3) -> list[str]:
    """Passages sharing >= min_hits distinctive words with the question (for unanswerable checks)."""
    words = {w for w in re.findall(r"[a-z0-9']+", normalise(question)) if w not in STOPWORDS and len(w) > 3}
    hits = []
    for p in passages:
        text = normalise(p["text"])
        if sum(w in text for w in words) >= min_hits:
            hits.append(p["id"])
    return hits


def write_review(questions: list[dict], passages: list[dict]) -> Path:
    text_of = {p["id"]: p["text"] for p in passages}
    out = ROOT / "data" / "eval_set_review.md"
    lines = ["# Eval set review sheet", "",
             "For each question: is the gold answer right, and does the passage really say it? "
             "Fix data/eval_set.jsonl where needed, then set \"checked\": true.", ""]
    for q in questions:
        lines += [f"## {q['qid']} ({q['type']}, {q['style']})", "", f"**Q:** {q['question']}", "",
                  f"**Gold answer:** {q['gold_answer']}", ""]
        for pid in q["gold_ids"]:
            lines += [f"> `{pid}`: {text_of[pid]}", ""]
        if not q["gold_ids"]:
            lines += ["> (unanswerable: check the answer is NOT in any document)", ""]
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> int:
    from rag.corpus import load_passages

    passages = load_passages()
    questions = load_eval_set()
    try:
        resolve(questions, passages)
    except ValueError as err:
        print(err)
        return 1
    counts: dict[str, int] = {}
    for q in questions:
        counts[q["type"]] = counts.get(q["type"], 0) + 1
    print(f"{len(questions)} questions: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    print(f"all evidence quotes found in {len(passages)} passages")
    for q in questions:
        if q["type"] == "unanswerable":
            hits = keyword_hits(q["question"], passages)
            if hits:
                print(f"  check {q['qid']} (unanswerable) by hand, keyword overlap with: {', '.join(hits[:5])}")
    if "--review" in sys.argv:
        print(f"wrote {write_review(questions, passages).relative_to(ROOT)}")
    unchecked = sum(not q.get("checked") for q in questions)
    if unchecked:
        print(f"!! {unchecked} questions not yet marked \"checked\": true. Read each one against its "
              f"passage, fix it if needed, then set checked to true.")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
