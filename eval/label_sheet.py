"""Export 30 answers for YOU to label as faithful / not faithful (the human baseline).

    python -m eval.label_sheet

Writes results/labels/labeling_sheet.csv. The sheet is blind: it shows the
question, the 3 passages and the answer, but NOT the judge or NLI verdicts, so
your labels can't be influenced by them. It refuses to overwrite a sheet that
already has labels (use --force).

The 30 are a seeded random sample of non-abstaining answers (an "I don't know" is
faithful by definition, so labelling those adds nothing), topped up with
abstentions only if there are fewer than 30.

HOW TO LABEL (fill the `faithful` column with yes / no / unsure):
  yes    every factual claim in the answer is supported by the passages shown
  no     the answer states anything the passages don't support or contradict,
         including true facts from outside knowledge
  unsure you can't decide (these rows are left out of the agreement numbers)
Judge only against the passages, not the gold answer or what you know. Ignore style.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANSWERS = ROOT / "results" / "answers.jsonl"
SHEET = ROOT / "results" / "labels" / "labeling_sheet.csv"
N = 30
SEED = 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if SHEET.exists() and not args.force:
        with SHEET.open(encoding="utf-8") as fh:
            if any(row.get("faithful", "").strip() for row in csv.DictReader(fh)):
                print(f"{SHEET.relative_to(ROOT)} already has labels; not overwriting (use --force).")
                return 1

    rows = [json.loads(line) for line in ANSWERS.read_text(encoding="utf-8").splitlines()]
    rng = random.Random(SEED)
    answered = [r for r in rows if not r["abstained"]]
    abstained = [r for r in rows if r["abstained"]]
    rng.shuffle(answered)
    rng.shuffle(abstained)
    sample = (answered + abstained)[:N]
    sample.sort(key=lambda r: r["qid"])

    SHEET.parent.mkdir(parents=True, exist_ok=True)
    with SHEET.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["qid", "question", "passages", "answer", "faithful", "notes"])
        for r in sample:
            passages = "\n\n".join(f"[{i}] {p['text']}" for i, p in enumerate(r["context"], start=1))
            writer.writerow([r["qid"], r["question"], passages, r["answer"], "", ""])
    print(f"wrote {len(sample)} rows -> {SHEET.relative_to(ROOT)}. Open it in Excel/Numbers/Sheets, "
          "fill the 'faithful' column (yes/no/unsure), save as CSV, then run: python -m eval.agreement")
    return 0


if __name__ == "__main__":
    sys.exit(main())
