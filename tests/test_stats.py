from __future__ import annotations

import math
import random

import pytest

from evalwatch import stats


def test_bootstrap_ci_brackets_mean_and_is_deterministic():
    rng = random.Random(0)
    xs = [rng.random() for _ in range(300)]
    lo, hi = stats.bootstrap_ci(xs)
    assert lo < stats.mean(xs) < hi
    assert stats.bootstrap_ci(xs) == (lo, hi)


def test_bootstrap_ci_edge_cases():
    assert all(math.isnan(v) for v in stats.bootstrap_ci([]))
    assert stats.bootstrap_ci([0.3]) == (0.3, 0.3)
    assert stats.bootstrap_ci([1.0] * 10) == (1.0, 1.0)


def test_quantile_matches_known_values():
    assert stats.quantile([1, 2, 3, 4], 0.5) == 2.5
    assert stats.quantile([5], 0.95) == 5


def test_compare_means_detects_real_difference():
    rng = random.Random(1)
    a = [rng.gauss(0.70, 0.1) for _ in range(150)]
    b = [rng.gauss(0.60, 0.1) for _ in range(150)]
    r = stats.compare_means(a, b)
    assert r.delta < 0 and r.ci_high < 0 and r.p_value < 0.01


def test_compare_means_no_false_alarm_on_same_distribution():
    rng = random.Random(2)
    a = [rng.random() for _ in range(120)]
    b = [rng.random() for _ in range(120)]
    r = stats.compare_means(a, b)
    assert r.p_value > 0.05 and r.ci_low < 0 < r.ci_high


def test_paired_test_is_more_sensitive_than_unpaired():
    rng = random.Random(3)
    difficulty = [rng.random() for _ in range(40)]
    base = [d for d in difficulty]
    cand = [d + 0.03 + rng.gauss(0, 0.01) for d in difficulty]
    assert stats.compare_means(base, cand, paired=True).p_value < 0.01
    assert stats.compare_means(base, cand, paired=False).p_value > 0.05


def test_large_sample_path_agrees_with_permutation(monkeypatch):
    rng = random.Random(4)
    a = [rng.random() for _ in range(400)]
    b = [rng.random() + 0.05 for _ in range(400)]
    fast = stats.compare_means(a, b)
    monkeypatch.setattr(stats, "LARGE_SAMPLE", 10**9)
    slow = stats.compare_means(a, b)
    assert abs(fast.p_value - slow.p_value) < 0.01


def test_compare_means_validates_input():
    with pytest.raises(ValueError):
        stats.compare_means([], [1.0])
    with pytest.raises(ValueError):
        stats.compare_means([1.0, 2.0], [1.0], paired=True)


def test_psi_stable_vs_shifted():
    rng = random.Random(5)
    ref = [rng.gauss(0, 1) for _ in range(2000)]
    same = [rng.gauss(0, 1) for _ in range(2000)]
    shifted = [rng.gauss(1, 1) for _ in range(2000)]
    assert stats.psi(ref, same) < 0.1
    assert stats.psi(ref, shifted) > 0.25


def test_rolling_zscores_flags_drop():
    z = stats.rolling_zscores([0.9, 0.91, 0.89, 0.9, 0.92, 0.9, 0.91, 0.5])
    assert z[0] is None and z[-1] < -3


def test_holm_bonferroni():
    assert stats.holm_bonferroni([0.001, 0.04, 0.03], alpha=0.05) == [True, False, False]
    assert stats.holm_bonferroni([0.001, 0.01, 0.02], alpha=0.05) == [True, True, True]
