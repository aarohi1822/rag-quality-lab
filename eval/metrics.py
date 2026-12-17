"""Pure-Python metrics (no models), shared by the eval scripts and unit-tested."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence


def hit_at_k(ranked: Sequence[str], gold: Sequence[str], k: int) -> float:
    """1.0 if any gold passage is in the top-k, else 0.0."""
    return float(bool(set(ranked[:k]) & set(gold)))


def all_groups_at_k(ranked: Sequence[str], groups: Sequence[Sequence[str]], k: int) -> float:
    """1.0 if every evidence group has at least one passage in the top-k (for two-document questions)."""
    top = set(ranked[:k])
    return float(all(top & set(g) for g in groups))


def reciprocal_rank(ranked: Sequence[str], gold: Sequence[str], k: int = 10) -> float:
    """1 / rank of the first gold passage within the top-k, else 0. Averaged, this is MRR@k."""
    gold_set = set(gold)
    for rank, pid in enumerate(ranked[:k], start=1):
        if pid in gold_set:
            return 1.0 / rank
    return 0.0


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def percentile(values: Sequence[float], q: float) -> float:
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def bootstrap_ci(values: Sequence, stat: Callable = mean, n_resamples: int = 2000,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap 95% CI: resample questions with replacement, recompute the stat."""
    rng = random.Random(seed)
    n = len(values)
    stats = []
    for _ in range(n_resamples):
        s = stat([values[rng.randrange(n)] for _ in range(n)])
        if not math.isnan(s):
            stats.append(s)
    if not stats:
        return (float("nan"), float("nan"))
    stats.sort()
    return stats[int(alpha / 2 * len(stats))], stats[min(len(stats) - 1, int((1 - alpha / 2) * len(stats)))]


def confusion(human: Sequence[bool], method: Sequence[bool]) -> dict[str, int]:
    if len(human) != len(method):
        raise ValueError("length mismatch")
    pairs = list(zip(human, method, strict=True))
    return {
        "both_yes": sum(h and m for h, m in pairs),
        "both_no": sum((not h) and (not m) for h, m in pairs),
        "human_yes_method_no": sum(h and not m for h, m in pairs),
        "human_no_method_yes": sum((not h) and m for h, m in pairs),
    }


def accuracy(human: Sequence[bool], method: Sequence[bool]) -> float:
    return mean([float(h == m) for h, m in zip(human, method, strict=True)])


def cohen_kappa(human: Sequence[bool], method: Sequence[bool]) -> float:
    """Agreement corrected for chance: (p_observed - p_chance) / (1 - p_chance).

    0 means no better than chance (e.g. a method that always says "faithful"),
    1 means perfect agreement. Returns nan when chance agreement is 1.
    """
    n = len(human)
    c = confusion(human, method)
    p_o = (c["both_yes"] + c["both_no"]) / n
    p_h, p_m = sum(human) / n, sum(method) / n
    p_e = p_h * p_m + (1 - p_h) * (1 - p_m)
    if math.isclose(p_e, 1.0):
        return float("nan")
    return (p_o - p_e) / (1 - p_e)


def kappa_ci(human: Sequence[bool], method: Sequence[bool], seed: int = 0) -> tuple[float, float]:
    pairs = list(zip(human, method, strict=True))
    return bootstrap_ci(pairs, stat=lambda ps: cohen_kappa([p[0] for p in ps], [p[1] for p in ps]),
                        seed=seed)
