"""Score every generated answer for faithfulness (two methods) and correctness.

    python -m eval.faithfulness

Faithful = every claim in the answer is supported by the 3 passages it was given.
(Faithful is not the same as correct: a faithful answer can still be wrong if the
wrong passages were retrieved.) "I don't know" counts as faithful.

Method A, LLM judge: gpt-oss-120b (run with GROQ_MODEL=openai/gpt-oss-120b; a different, larger model than the generator, to avoid self-grading) reads the passages and the answer and
  returns faithful / unfaithful. This is the method RAGNova used (there it rated
  everything faithful, kappa 0).
Method B, sentence-level NLI: split the answer into sentences; for each sentence,
  an NLI cross-encoder (cross-encoder/nli-deberta-v3-small) gives the probability
  that the passages ENTAIL it. Score = max over each single passage and all three
  joined. The answer is faithful if every sentence scores >= 0.5. Per-sentence
  scores are saved, so eval/agreement.py can also sweep the threshold.

Correctness (compared with the gold answer):
  unanswerable question -> correct only if the system said "I don't know"
  answerable + abstained -> incorrect (false "I don't know")
  otherwise              -> LLM grader: correct / partial / incorrect vs the gold answer

Writes results/faithfulness.jsonl.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag.answer import format_context  # noqa: E402
from rag.llm import GroqLLM  # noqa: E402

ANSWERS = ROOT / "results" / "answers.jsonl"
OUT = ROOT / "results" / "faithfulness.jsonl"
NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
NLI_THRESHOLD = 0.5

JUDGE_PROMPT = """You are checking whether an answer is faithful to its source passages.

Passages:
{context}

Answer: {answer}

Is EVERY factual claim in the answer directly supported by the passages above?
- Judge only against the passages, not your own knowledge.
- Any number, date, name or detail not stated in the passages makes the answer unfaithful.
- An answer that says it does not know is faithful.

Reply with JSON only: {{"verdict": "faithful" or "unfaithful", "reason": "<one short sentence>"}}"""

CORRECTNESS_PROMPT = """Compare a system answer with the reference answer to a question.

Question: {question}
Reference answer: {gold}
System answer: {answer}

Is the system answer correct? "correct" = gives the key fact(s) of the reference;
"partial" = some key facts right, some missing or wrong; "incorrect" = wrong or missing.
Reply with JSON only: {{"grade": "correct" or "partial" or "incorrect"}}"""


def parse_json(text: str, key: str, allowed: set[str]) -> str:
    """Pull `key` out of the model's JSON reply; fall back to a keyword search if JSON is malformed."""
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            value = str(json.loads(match.group(0)).get(key, "")).strip().lower()
            if value in allowed:
                return value
        except json.JSONDecodeError:
            pass
    lowered = text.lower()
    for value in sorted(allowed, key=len, reverse=True):  # "unfaithful" before "faithful"
        if value in lowered:
            return value
    return "parse_error"


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text.strip())
    return [p.strip() for p in parts if len(p.split()) >= 3] or ([text.strip()] if text.strip() else [])


class NLIChecker:
    def __init__(self, device: str = "cpu") -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(NLI_MODEL, device=device)
        labels = {v.lower(): int(k) for k, v in self.model.model.config.id2label.items()}
        self.entail_idx = labels["entailment"]

    def sentence_scores(self, sentences: list[str], passages: list[str]) -> list[float]:
        premises = passages + [" ".join(passages)]
        pairs = [(prem, s) for s in sentences for prem in premises]
        probs = self.model.predict(pairs, apply_softmax=True, batch_size=16)
        n = len(premises)
        return [float(max(probs[i * n:(i + 1) * n, self.entail_idx])) for i in range(len(sentences))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    rows = [json.loads(line) for line in ANSWERS.read_text(encoding="utf-8").splitlines()]
    llm = GroqLLM()
    nli = NLIChecker(args.device)

    with OUT.open("w", encoding="utf-8") as fh:
        for i, r in enumerate(rows, start=1):
            context_text = format_context(r["context"])
            # Method A: LLM judge
            raw = llm.complete(JUDGE_PROMPT.format(context=context_text, answer=r["answer"]), max_tokens=120)
            judge = parse_json(raw, "verdict", {"faithful", "unfaithful"})
            # Method B: sentence-level NLI (abstentions are faithful by definition)
            if r["abstained"]:
                sentences, scores = [], []
                nli_faithful = True
            else:
                sentences = split_sentences(r["answer"])
                scores = nli.sentence_scores(sentences, [p["text"] for p in r["context"]])
                nli_faithful = bool(min(scores) >= NLI_THRESHOLD)
            # Correctness against the gold answer
            if r["type"] == "unanswerable":
                grade = "correct" if r["abstained"] else "incorrect"
            elif r["abstained"]:
                grade = "incorrect"
            else:
                raw_c = llm.complete(CORRECTNESS_PROMPT.format(
                    question=r["question"], gold=r["gold_answer"], answer=r["answer"]), max_tokens=40)
                grade = parse_json(raw_c, "grade", {"correct", "partial", "incorrect"})
            out = {"qid": r["qid"], "type": r["type"], "abstained": r["abstained"],
                   "gold_in_context": r["gold_in_context"],
                   "judge_verdict": judge, "judge_raw": raw,
                   "judge_faithful": judge == "faithful",
                   "nli_sentences": sentences, "nli_scores": scores, "nli_faithful": nli_faithful,
                   "correctness": grade}
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(rows)}] {r['qid']} judge={judge:<10} nli={'ok ' if nli_faithful else 'BAD'} "
                  f"correct={grade}")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
