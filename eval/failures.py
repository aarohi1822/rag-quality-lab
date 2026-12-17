"""List the bad answers and suggest a failure category for each.

    python -m eval.failures

A row is a failure if: the answer is not fully correct, OR either faithfulness
method flagged it, OR (unanswerable question) the system answered instead of
saying "I don't know".

Suggested category (a starting point; YOU decide the final one):
  retrieval_miss        no gold passage in the 3 passages given to the LLM
  needed_two_chunks     2-document question and only one document's passage was retrieved
  ignored_context       gold passage WAS retrieved, but the answer is wrong or says "I don't know"
  hallucination         answered an unanswerable question, or an answer was flagged unfaithful
  other                 anything else (e.g. the grader or the gold answer is wrong)

Writes results/failures.csv. Open it, read each row, fill `final_category` and a
short `note`, then run: python -m eval.report
Existing final_category/note values are kept when you re-run this script.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANSWERS = ROOT / "results" / "answers.jsonl"
FAITH = ROOT / "results" / "faithfulness.jsonl"
OUT = ROOT / "results" / "failures.csv"
CATEGORIES = ("retrieval_miss", "needed_two_chunks", "ignored_context", "hallucination", "other")
FIELDS = ["qid", "type", "question", "gold_answer", "answer", "correctness", "judge_faithful",
          "nli_faithful", "gold_in_context", "context_ids", "suggested_category", "final_category", "note"]


def suggest(a: dict, f: dict) -> str:
    if a["type"] == "unanswerable":
        return "hallucination"
    if a["type"] == "multi" and a["gold_in_context"] and not a["all_groups_in_context"]:
        return "needed_two_chunks"
    if not a["gold_in_context"]:
        return "retrieval_miss"
    if not (f["judge_faithful"] and f["nli_faithful"]) and not a["abstained"]:
        return "hallucination"
    return "ignored_context"


def is_failure(a: dict, f: dict) -> bool:
    if a["type"] == "unanswerable":
        return not a["abstained"]
    return f["correctness"] != "correct" or not f["judge_faithful"] or not f["nli_faithful"]


def main() -> None:
    answers = {r["qid"]: r for r in map(json.loads, ANSWERS.read_text(encoding="utf-8").splitlines())}
    faith = {r["qid"]: r for r in map(json.loads, FAITH.read_text(encoding="utf-8").splitlines())}
    kept = {}
    if OUT.exists():
        with OUT.open(encoding="utf-8") as fh:
            kept = {r["qid"]: r for r in csv.DictReader(fh)}

    rows = []
    for qid, a in answers.items():
        f = faith[qid]
        if not is_failure(a, f):
            continue
        prev = kept.get(qid, {})
        rows.append({
            "qid": qid, "type": a["type"], "question": a["question"], "gold_answer": a["gold_answer"],
            "answer": a["answer"], "correctness": f["correctness"], "judge_faithful": f["judge_faithful"],
            "nli_faithful": f["nli_faithful"], "gold_in_context": a["gold_in_context"],
            "context_ids": " ".join(a["context_ids"]), "suggested_category": suggest(a, f),
            "final_category": prev.get("final_category", ""), "note": prev.get("note", ""),
        })
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["suggested_category"]] = counts.get(r["suggested_category"], 0) + 1
    print(f"{len(rows)} failures of {len(answers)} answers -> {OUT.relative_to(ROOT)}")
    print("suggested categories:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print("Next: fill final_category (one of " + ", ".join(CATEGORIES) + ") and note, then python -m eval.report")


if __name__ == "__main__":
    sys.exit(main())
