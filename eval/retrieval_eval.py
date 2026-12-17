"""Retrieval hit-rate: Hit@1/3/5/10 and MRR@10 for each retrieval set-up.

    python -m eval.retrieval_eval                 # all four set-ups
    python -m eval.retrieval_eval --modes bm25    # just one (no model download)

Scored on answerable questions only (single + multi). A question is a hit at k if
any gold passage is in the top k. For the 4 two-document questions, "Both@5" also
reports whether passages from BOTH documents made the top 5.

Writes results/retrieval.md (table), results/retrieval.json (numbers) and
results/retrieval_per_question.jsonl (ranks, used by the failure analysis).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.eval_set import load_eval_set, resolve  # noqa: E402
from eval.metrics import (  # noqa: E402
    all_groups_at_k,
    bootstrap_ci,
    hit_at_k,
    mean,
    percentile,
    reciprocal_rank,
)
from rag.corpus import load_passages  # noqa: E402
from rag.retrieve import MODES, Retriever  # noqa: E402

KS = (1, 3, 5, 10)
LABELS = {"bm25": "BM25 only", "faiss": "FAISS only", "hybrid": "Hybrid (RRF)",
          "hybrid_rerank": "Hybrid + cross-encoder rerank"}
RESULTS = ROOT / "results"


def evaluate(retriever: Retriever, questions: list[dict], modes: list[str]) -> tuple[dict, list[dict]]:
    answerable = [q for q in questions if q["type"] != "unanswerable"]
    multi = [q for q in answerable if q["type"] == "multi"]
    summary, per_q = {}, []
    for mode in modes:
        retriever.search(answerable[0]["question"], 10, mode)  # warm-up: load models before timing
        rows, latencies = [], []
        for q in answerable:
            t0 = time.perf_counter()
            ranked = retriever.search(q["question"], 10, mode)
            latencies.append((time.perf_counter() - t0) * 1000)
            row = {"qid": q["qid"], "mode": mode, "type": q["type"], "style": q["style"], "ranked": ranked,
                   "rr": reciprocal_rank(ranked, q["gold_ids"], 10),
                   **{f"hit@{k}": hit_at_k(ranked, q["gold_ids"], k) for k in KS}}
            if q["type"] == "multi":
                row["both@5"] = all_groups_at_k(ranked, q["gold_groups"], 5)
            rows.append(row)
        per_q += rows
        stats = {}
        for name in [f"hit@{k}" for k in KS] + ["rr"]:
            vals = [r[name] for r in rows]
            stats[name] = {"mean": mean(vals), "ci": bootstrap_ci(vals)}
        stats["both@5"] = mean([r["both@5"] for r in rows if "both@5" in r])
        for style in ("lexical", "paraphrase"):
            stats[f"hit@5_{style}"] = mean([r["hit@5"] for r in rows if r["style"] == style])
        stats["latency_ms_p50"] = percentile(latencies, 50)
        stats["n"] = len(rows)
        summary[mode] = stats
        print(f"{LABELS[mode]:<32} Hit@5={stats['hit@5']['mean']:.3f}  MRR@10={stats['rr']['mean']:.3f}")
    summary["_meta"] = {"n_answerable": len(answerable), "n_multi": len(multi)}
    return summary, per_q


def to_markdown(summary: dict, n_passages: int, n_docs: int) -> str:
    meta = summary["_meta"]
    lines = [
        f"Retrieval on {meta['n_answerable']} answerable questions ({meta['n_multi']} need two documents), "
        f"{n_passages} passages from {n_docs} documents. 95% bootstrap CIs in brackets. "
        "Latency is retrieval only, median per query.",
        "",
        "| Set-up | Hit@1 | Hit@3 | Hit@5 [95% CI] | Hit@10 | MRR@10 [95% CI] | Both@5 (2-doc qs) | p50 latency |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for mode, s in summary.items():
        if mode.startswith("_"):
            continue
        h5, rr = s["hit@5"], s["rr"]
        lines.append(
            f"| {LABELS[mode]} | {s['hit@1']['mean']:.3f} | {s['hit@3']['mean']:.3f} | "
            f"{h5['mean']:.3f} [{h5['ci'][0]:.2f}-{h5['ci'][1]:.2f}] | {s['hit@10']['mean']:.3f} | "
            f"{rr['mean']:.3f} [{rr['ci'][0]:.2f}-{rr['ci'][1]:.2f}] | {s['both@5']:.2f} | "
            f"{s['latency_ms_p50']:.1f} ms |")
    lines += ["", "Hit@5 by question style:", "", "| Set-up | lexical | paraphrase |", "|---|---|---|"]
    for mode, s in summary.items():
        if not mode.startswith("_"):
            lines.append(f"| {LABELS[mode]} | {s['hit@5_lexical']:.3f} | {s['hit@5_paraphrase']:.3f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    parser.add_argument("--device", default="cpu", help="cpu, or mps on an Apple-silicon Mac")
    args = parser.parse_args()

    passages = load_passages()
    questions = resolve(load_eval_set(), passages)
    summary, per_q = evaluate(Retriever(passages, device=args.device), questions, args.modes)

    RESULTS.mkdir(exist_ok=True)
    n_docs = len({p["doc"] for p in passages})
    (RESULTS / "retrieval.md").write_text(to_markdown(summary, len(passages), n_docs))
    (RESULTS / "retrieval.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (RESULTS / "retrieval_per_question.jsonl").open("w") as fh:
        for row in per_q:
            fh.write(json.dumps(row) + "\n")
    print("wrote results/retrieval.md")


if __name__ == "__main__":
    main()
