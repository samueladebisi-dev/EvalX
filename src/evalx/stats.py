"""Statistics for deciding whether a change is real.

Resampling methods (bootstrap, permutation test) make no assumption about the shape of the score
distribution, which matters here: most evaluator scores are bounded, skewed or binary. Everything is
vectorised with NumPy and seeded, so the same data always gives the same answer.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

_CHUNK = 256  # resamples per batch, keeps memory flat for large samples
LARGE_SAMPLE = 200  # above this per side, unpaired tests use the normal approximation


def mean(xs: Sequence[float]) -> float:
    return float(np.mean(xs)) if len(xs) else float("nan")


def quantile(xs: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile (numpy's default method)."""
    return float(np.quantile(np.asarray(xs, dtype=float), q)) if len(xs) else float("nan")


def _boot_means(x: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    out = np.empty(n_boot)
    for start in range(0, n_boot, _CHUNK):
        k = min(_CHUNK, n_boot - start)
        out[start : start + k] = x[rng.integers(0, len(x), size=(k, len(x)))].mean(axis=1)
    return out


def bootstrap_ci(
    xs: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 7
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean."""
    x = np.asarray(xs, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan")
    if len(x) == 1 or np.all(x == x[0]):
        return float(x[0]), float(x[0])
    means = _boot_means(x, n_boot, np.random.default_rng(seed))
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


@dataclass(frozen=True)
class DiffResult:
    delta: float
    ci_low: float
    ci_high: float
    p_value: float


def compare_means(
    baseline: Sequence[float],
    candidate: Sequence[float],
    paired: bool = False,
    n_boot: int = 2000,
    n_perm: int = 2000,
    alpha: float = 0.05,
    seed: int = 7,
) -> DiffResult:
    """Difference candidate - baseline, with a bootstrap CI and a permutation-test p-value.

    ``paired=True`` is for the same test cases answered by two versions (an offline eval run). It
    resamples the per-case differences and randomly flips their signs, which is far more sensitive
    than an unpaired test because the difficulty of each case cancels out.
    """
    b = np.asarray(baseline, dtype=float)
    c = np.asarray(candidate, dtype=float)
    if len(b) == 0 or len(c) == 0:
        raise ValueError("both samples must be non-empty")
    rng = np.random.default_rng(seed)
    observed = float(c.mean() - b.mean())
    extreme = 0

    if paired:
        if len(b) != len(c):
            raise ValueError("paired samples must have equal length")
        d = c - b
        boots = _boot_means(d, n_boot, rng)
        for start in range(0, n_perm, _CHUNK):
            k = min(_CHUNK, n_perm - start)
            signs = rng.choice((-1.0, 1.0), size=(k, len(d)))
            extreme += int(np.sum(np.abs((signs * d).mean(axis=1)) >= abs(observed) - 1e-12))
    elif min(len(b), len(c)) >= LARGE_SAMPLE:
        # With hundreds of points per side the sampling distribution of the mean is close to normal
        # (central limit theorem), so Welch's test gives the same answer as a permutation test,
        # thousands of times faster. This is the path production monitoring takes.
        boots = _boot_means(c, n_boot, rng) - _boot_means(b, n_boot, rng)
        se = math.sqrt(b.var(ddof=1) / len(b) + c.var(ddof=1) / len(c))
        p = 1.0 if se == 0 else math.erfc(abs(observed) / se / math.sqrt(2))
        lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
        return DiffResult(observed, float(lo), float(hi), max(p, 1e-6))
    else:
        boots = _boot_means(c, n_boot, rng) - _boot_means(b, n_boot, rng)
        pooled = np.concatenate([b, c])
        nb = len(b)
        for start in range(0, n_perm, _CHUNK):
            k = min(_CHUNK, n_perm - start)
            perm = rng.permuted(np.tile(pooled, (k, 1)), axis=1)
            diffs = perm[:, nb:].mean(axis=1) - perm[:, :nb].mean(axis=1)
            extreme += int(np.sum(np.abs(diffs) >= abs(observed) - 1e-12))

    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return DiffResult(observed, float(lo), float(hi), (extreme + 1) / (n_perm + 1))


def psi(expected: Sequence[float], actual: Sequence[float], bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index between two samples, using quantile bins of ``expected``.

    Rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 significant shift.
    """
    e, a = np.asarray(expected, dtype=float), np.asarray(actual, dtype=float)
    if len(e) == 0 or len(a) == 0:
        return float("nan")
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)[1:-1]))
    e_share = np.maximum(
        np.bincount(np.searchsorted(edges, e, side="left"), minlength=len(edges) + 1) / len(e), eps
    )
    a_share = np.maximum(
        np.bincount(np.searchsorted(edges, a, side="left"), minlength=len(edges) + 1) / len(a), eps
    )
    return float(np.sum((a_share - e_share) * np.log(a_share / e_share)))


def rolling_zscores(xs: Sequence[float], window: int = 7) -> list[float | None]:
    """z-score of each point against the ``window`` points before it (None until enough history)."""
    out: list[float | None] = []
    for i, x in enumerate(xs):
        hist = xs[max(0, i - window) : i]
        if len(hist) < max(3, window // 2):
            out.append(None)
            continue
        m = sum(hist) / len(hist)
        sd = math.sqrt(sum((h - m) ** 2 for h in hist) / (len(hist) - 1))
        out.append((x - m) / sd if sd > 1e-9 else 0.0)
    return out


def holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> list[bool]:
    """Which hypotheses stay significant when many metrics are tested at once."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    reject = [False] * len(p_values)
    m = len(p_values)
    for rank, i in enumerate(order):
        if p_values[i] <= alpha / (m - rank):
            reject[i] = True
        else:
            break
    return reject
