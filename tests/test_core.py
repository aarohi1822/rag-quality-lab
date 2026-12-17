"""Unit tests that need no models and no API key:  pytest -q"""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.eval_set import load_eval_set, normalise, resolve  # noqa: E402
from eval.faithfulness import parse_json, split_sentences  # noqa: E402
from eval.metrics import all_groups_at_k, cohen_kappa, hit_at_k, reciprocal_rank  # noqa: E402
from rag.answer import is_abstention  # noqa: E402
from rag.corpus import load_passages  # noqa: E402
from rag.retrieve import rrf_fuse  # noqa: E402


def test_hit_and_mrr():
    ranked = ["a", "b", "c", "d"]
    assert hit_at_k(ranked, ["c"], 2) == 0.0
    assert hit_at_k(ranked, ["c"], 3) == 1.0
    assert reciprocal_rank(ranked, ["c"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(ranked, ["z"]) == 0.0


def test_all_groups():
    assert all_groups_at_k(["a", "x", "b"], [["a"], ["b"]], 3) == 1.0
    assert all_groups_at_k(["a", "x", "b"], [["a"], ["b"]], 2) == 0.0


def test_kappa():
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    human = [True] * 5 + [False] * 5
    method = [True] * 4 + [False] + [True] * 2 + [False] * 3  # p_o = 0.7, p_e = 0.5
    assert cohen_kappa(human, method) == pytest.approx(0.4)
    # A method that always says "faithful" has kappa 0 (no better than chance).
    assert cohen_kappa([True, False, True], [True, True, True]) == pytest.approx(0.0)
    assert math.isnan(cohen_kappa([True, True], [True, True]))


def test_rrf_rewards_agreement():
    # "b" is 2nd in both lists, so it beats "a" (1st in one list only).
    assert rrf_fuse([["a", "b"], ["c", "b"]])[0] == "b"


@pytest.mark.parametrize("text,expected", [
    ("I don't know.", True),
    ("I don’t know", True),
    ("The passages do not mention Kenya's penalties.", True),
    ("The AI Act entered into force on 1 August 2024.", False),
])
def test_abstention(text, expected):
    assert is_abstention(text) is expected


def test_parse_json():
    allowed = {"faithful", "unfaithful"}
    assert parse_json('{"verdict": "unfaithful", "reason": "x"}', "verdict", allowed) == "unfaithful"
    assert parse_json('Sure! {"verdict": "faithful"}', "verdict", allowed) == "faithful"
    assert parse_json("The answer is unfaithful.", "verdict", allowed) == "unfaithful"
    assert parse_json("???", "verdict", allowed) == "parse_error"


def test_split_sentences():
    assert split_sentences("It was 2004. Visa joined in 2006.") == ["It was 2004.", "Visa joined in 2006."]


def test_normalise_dashes():
    assert normalise("Sarbanes–Oxley  Act") == "sarbanes-oxley act"


def test_eval_set_resolves_against_corpus():
    questions = resolve(load_eval_set(), load_passages())
    assert len(questions) >= 40
    assert sum(q["type"] == "unanswerable" for q in questions) >= 5
    for q in questions:
        if q["type"] == "unanswerable":
            assert q["gold_ids"] == []
        else:
            assert q["gold_ids"], q["qid"]
        if q["type"] == "multi":
            assert len(q["gold_groups"]) == 2
