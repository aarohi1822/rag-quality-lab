"""End-to-end smoke test of the eval scripts with fake models (no downloads, no API key).

Checks that generate -> faithfulness -> label_sheet -> agreement -> failures -> report
run and produce well-formed files. The numbers are meaningless; real results come
from running the scripts with the real models.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import eval.agreement as agreement  # noqa: E402
import eval.failures as failures  # noqa: E402
import eval.faithfulness as faithfulness  # noqa: E402
import eval.generate as generate  # noqa: E402
import eval.label_sheet as label_sheet  # noqa: E402
import eval.report as report  # noqa: E402


class FakeLLM:
    def complete(self, prompt: str, max_tokens: int = 300) -> str:
        if "faithful to its source passages" in prompt:
            return '{"verdict": "faithful", "reason": "fake"}'
        if "Compare a system answer" in prompt:
            return '{"grade": "correct"}'
        if "Kenya" in prompt or "Nigeria" in prompt:
            return "I don't know."
        return "The answer is in passage one. It is a fact."


class FakeRetriever:
    def __init__(self, passages, device="cpu"):
        from rag.retrieve import Retriever
        self.inner = Retriever(passages)

    def search(self, query, k, mode="hybrid_rerank"):
        return self.inner.search(query, k, "bm25")


class FakeNLI:
    def __init__(self, device="cpu"):
        pass

    def sentence_scores(self, sentences, passages):
        return [float(x) for x in np.linspace(0.3, 0.9, len(sentences))]


def test_pipeline(tmp_path, monkeypatch):
    res = tmp_path / "results"
    (res / "labels").mkdir(parents=True)
    monkeypatch.setattr(generate, "OUT", res / "answers.jsonl")
    monkeypatch.setattr(generate, "GroqLLM", FakeLLM)
    monkeypatch.setattr(generate, "Retriever", FakeRetriever)
    monkeypatch.setattr(sys, "argv", ["x"])
    monkeypatch.setattr(generate, "ROOT", tmp_path)
    generate.main()

    monkeypatch.setattr(faithfulness, "ANSWERS", res / "answers.jsonl")
    monkeypatch.setattr(faithfulness, "OUT", res / "faithfulness.jsonl")
    monkeypatch.setattr(faithfulness, "GroqLLM", FakeLLM)
    monkeypatch.setattr(faithfulness, "NLIChecker", FakeNLI)
    monkeypatch.setattr(faithfulness, "ROOT", tmp_path)
    faithfulness.main()

    monkeypatch.setattr(label_sheet, "ANSWERS", res / "answers.jsonl")
    monkeypatch.setattr(label_sheet, "SHEET", res / "labels" / "labeling_sheet.csv")
    monkeypatch.setattr(label_sheet, "ROOT", tmp_path)
    assert label_sheet.main() == 0
    # pretend to be the human: alternate yes/no
    with (res / "labels" / "labeling_sheet.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 30
    for i, r in enumerate(rows):
        r["faithful"] = "yes" if i % 2 else "no"
    with (res / "labels" / "labeling_sheet.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    assert label_sheet.main() == 1  # refuses to overwrite labels

    monkeypatch.setattr(agreement, "SHEET", res / "labels" / "labeling_sheet.csv")
    monkeypatch.setattr(agreement, "FAITH", res / "faithfulness.jsonl")
    monkeypatch.setattr(agreement, "ROOT", tmp_path)
    agreement.main()
    out = json.loads((res / "agreement.json").read_text())
    judge = out["results"][0]
    assert judge["faithful_rate"] == 1.0 and abs(judge["kappa"]) < 1e-9  # always-faithful judge -> kappa 0

    monkeypatch.setattr(failures, "ANSWERS", res / "answers.jsonl")
    monkeypatch.setattr(failures, "FAITH", res / "faithfulness.jsonl")
    monkeypatch.setattr(failures, "OUT", res / "failures.csv")
    monkeypatch.setattr(failures, "ROOT", tmp_path)
    failures.main()

    (res / "retrieval.md").write_text("table\n")
    monkeypatch.setattr(report, "R", res)
    report.main()
    text = (res / "RESULTS.md").read_text()
    assert "Answer quality" in text and "What failed" in text
