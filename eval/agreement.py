"""How well do the two faithfulness methods agree with my human labels?

    python -m eval.agreement

Reads results/labels/labeling_sheet.csv (your yes/no labels) and
results/faithfulness.jsonl (judge + NLI verdicts). For each method reports
accuracy, Cohen's kappa with a bootstrap 95% CI, how often it says "faithful",
and the confusion counts. Also sweeps the NLI threshold so you can see whether
0.5 was a reasonable choice (note: picking the best threshold on the same 30
labels is optimistic; say so if you use it).

Writes results/agreement.md and results/agreement.json.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.metrics import accuracy, cohen_kappa, confusion, kappa_ci  # noqa: E402

SHEET = ROOT / "results" / "labels" / "labeling_sheet.csv"
FAITH = ROOT / "results" / "faithfulness.jsonl"
THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def load_labels() -> dict[str, bool]:
    labels, unsure, blank = {}, 0, 0
    with SHEET.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            value = row["faithful"].strip().lower()
            if value in {"yes", "y", "1", "true"}:
                labels[row["qid"]] = True
            elif value in {"no", "n", "0", "false"}:
                labels[row["qid"]] = False
            elif value == "unsure":
                unsure += 1
            else:
                blank += 1
    if blank:
        raise SystemExit(f"{blank} rows in {SHEET.name} have no label yet. Fill yes/no/unsure first.")
    print(f"{len(labels)} labelled rows ({unsure} unsure, excluded)")
    return labels


def score(name: str, human: list[bool], method: list[bool]) -> dict:
    return {"method": name, "n": len(human), "accuracy": accuracy(human, method),
            "kappa": cohen_kappa(human, method), "kappa_ci": kappa_ci(human, method),
            "faithful_rate": sum(method) / len(method), "confusion": confusion(human, method)}


def fmt(x: float) -> str:
    return "nan" if x != x else f"{x:.2f}"


def main() -> None:
    labels = load_labels()
    faith = {r["qid"]: r for r in map(json.loads, FAITH.read_text(encoding="utf-8").splitlines())}
    qids = sorted(q for q in labels if q in faith)
    human = [labels[q] for q in qids]

    def nli_at(t: float) -> list[bool]:
        return [faith[q]["abstained"] or min(faith[q]["nli_scores"]) >= t for q in qids]

    results = [
        score("LLM judge (gpt-oss-120b)", human, [faith[q]["judge_faithful"] for q in qids]),
        score("Sentence NLI (threshold 0.5)", human, nli_at(0.5)),
        score("Baseline: always 'faithful'", human, [True] * len(qids)),
    ]
    sweep = [{"threshold": t, **{k: v for k, v in score("nli", human, nli_at(t)).items()
                                 if k in ("accuracy", "kappa", "faithful_rate")}} for t in THRESHOLDS]

    human_rate = sum(human) / len(human)
    lines = [
        f"Faithfulness methods vs my labels on {len(qids)} answers "
        f"(I labelled {human_rate:.0%} of them faithful). 95% bootstrap CI for kappa.",
        "",
        "| Method | Accuracy | Cohen's kappa [95% CI] | Says 'faithful' | Missed unfaithful (human no, method yes) | False alarms (human yes, method no) |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        c = r["confusion"]
        lines.append(f"| {r['method']} | {r['accuracy']:.2f} | {fmt(r['kappa'])} "
                     f"[{fmt(r['kappa_ci'][0])} to {fmt(r['kappa_ci'][1])}] | {r['faithful_rate']:.0%} | "
                     f"{c['human_no_method_yes']} | {c['human_yes_method_no']} |")
    lines += ["", "NLI threshold sweep (chosen on the same labels, so optimistic):", "",
              "| Threshold | Accuracy | kappa | Says 'faithful' |", "|---|---|---|---|"]
    for s in sweep:
        lines.append(f"| {s['threshold']:.1f} | {s['accuracy']:.2f} | {fmt(s['kappa'])} | {s['faithful_rate']:.0%} |")

    disagreements = [q for q in qids if faith[q]["judge_faithful"] != labels[q] or nli_at(0.5)[qids.index(q)] != labels[q]]
    lines += ["", f"Rows where at least one method disagrees with me: {', '.join(disagreements) or 'none'}"]

    (ROOT / "results" / "agreement.md").write_text("\n".join(lines) + "\n")
    (ROOT / "results" / "agreement.json").write_text(json.dumps(
        {"results": results, "sweep": sweep, "qids": qids, "disagreements": disagreements}, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
