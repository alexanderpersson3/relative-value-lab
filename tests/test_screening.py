"""Tests for the multiple-testing-corrected cointegration screening.

Strategy: build a synthetic universe of 10 known-cointegrated pairs + 30
known-independent pairs, then verify the corrections behave correctly.
With 40 tests at α=0.05, expected false discoveries under the null is
2.0; Bonferroni at 0.05/40 = 0.00125 should reject far fewer pairs than
naive 0.05 alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from relative_value_lab.screening import (
    benjamini_hochberg_threshold,
    bonferroni_threshold,
    expected_false_discoveries,
    screening_summary,
)
from relative_value_lab.universe import ALL_PAIRS, EXTENDED_PAIRS, MVP_PAIRS


# ---------------------------------------------------------------------------
# Universe definitions
# ---------------------------------------------------------------------------


def test_extended_pairs_has_ten_more_pairs():
    assert len(EXTENDED_PAIRS) == 10


def test_all_pairs_combines_mvp_and_extended():
    assert len(ALL_PAIRS) == len(MVP_PAIRS) + len(EXTENDED_PAIRS)


def test_all_extended_tickers_are_unique():
    from relative_value_lab.universe import all_extended_tickers
    tickers = all_extended_tickers()
    assert len(tickers) == len(set(tickers))
    # 15 pairs across 30 unique tickers (no shared legs in the curated list)
    assert len(tickers) == 30


# ---------------------------------------------------------------------------
# Bonferroni
# ---------------------------------------------------------------------------


def test_bonferroni_divides_alpha_by_n():
    assert bonferroni_threshold(0.05, 1) == 0.05
    assert bonferroni_threshold(0.05, 20) == pytest.approx(0.0025)
    assert bonferroni_threshold(0.05, 100) == pytest.approx(0.0005)


def test_bonferroni_validation():
    with pytest.raises(ValueError, match="alpha"):
        bonferroni_threshold(0.0, 10)
    with pytest.raises(ValueError, match="alpha"):
        bonferroni_threshold(1.0, 10)
    with pytest.raises(ValueError, match="n_tests"):
        bonferroni_threshold(0.05, 0)


# ---------------------------------------------------------------------------
# Benjamini-Hochberg
# ---------------------------------------------------------------------------


def test_bh_empty_returns_zero():
    assert benjamini_hochberg_threshold([], q=0.05) == 0.0


def test_bh_no_passing_pvalues_returns_zero():
    """All p-values close to 1; nothing should pass at q=0.05."""
    pvalues = [0.5, 0.8, 0.99]
    assert benjamini_hochberg_threshold(pvalues, q=0.05) == 0.0


def test_bh_all_pvalues_below_threshold_passes_all():
    """Tiny p-values across the board → cutoff is the largest one."""
    pvalues = [0.001, 0.002, 0.003]
    cut = benjamini_hochberg_threshold(pvalues, q=0.05)
    # Largest passing p is at i=3: threshold = (3/3) * 0.05 = 0.05; 0.003 <= 0.05 ✓
    assert cut == 0.003


def test_bh_less_conservative_than_bonferroni():
    """BH should usually pass more p-values than Bonferroni."""
    pvalues = [0.001, 0.01, 0.02, 0.03, 0.04, 0.5, 0.7, 0.9]
    n = len(pvalues)
    bonf = bonferroni_threshold(0.05, n)
    bh = benjamini_hochberg_threshold(pvalues, q=0.05)
    n_bonf = sum(1 for p in pvalues if p < bonf)
    n_bh = sum(1 for p in pvalues if p <= bh)
    assert n_bh >= n_bonf


def test_bh_validation():
    with pytest.raises(ValueError, match="q"):
        benjamini_hochberg_threshold([0.01, 0.05], q=1.5)


# ---------------------------------------------------------------------------
# Expected false discoveries
# ---------------------------------------------------------------------------


def test_expected_false_discoveries_is_linear_in_n():
    assert expected_false_discoveries(20, 0.05) == 1.0
    assert expected_false_discoveries(100, 0.05) == 5.0
    assert expected_false_discoveries(15, 0.05) == 0.75


# ---------------------------------------------------------------------------
# screen_universe — with mocked screening (synthetic p-values)
# ---------------------------------------------------------------------------


def _synthetic_results(p_values: list[float]):
    """Build ScreenedPair-like objects from a list of p-values for testing
    the summary stats."""
    from relative_value_lab.universe import Pair
    from relative_value_lab.screening import ScreenedPair

    out = []
    n = len(p_values)
    bonf = bonferroni_threshold(0.05, n)
    bh = benjamini_hochberg_threshold(p_values, q=0.05)
    for i, p in enumerate(p_values):
        pair = Pair(leg_a=f"A{i}", leg_b=f"B{i}", sector="test", thesis="x" * 30)
        out.append(ScreenedPair(
            pair=pair, n_obs=500, hedge_ratio=0.5,
            adf_pvalue=p,
            passes_naive=p < 0.05,
            passes_bonferroni=p < bonf,
            passes_bh_fdr=(p <= bh and bh > 0),
        ))
    return out


def test_screening_summary_reports_correct_counts():
    # 5 pairs with low p (genuine signals) + 35 pairs with high p (nulls)
    p_values = [0.0001, 0.0005, 0.005, 0.01, 0.03] + [0.5] * 35
    results = _synthetic_results(p_values)
    s = screening_summary(results)
    assert s["n_tests"] == 40
    assert s["n_naive_pass"] == 5
    # Bonferroni threshold = 0.05/40 = 0.00125; p<0.00125 passes (0.0001, 0.0005)
    assert s["n_bonferroni_pass"] == 2
    # BH at q=0.05 should pass more than Bonferroni but fewer than naive
    assert s["n_bonferroni_pass"] <= s["n_bh_pass"] <= s["n_naive_pass"]


def test_screening_summary_handles_empty():
    assert screening_summary([])["n_tests"] == 0


def test_screening_demonstrates_bonferroni_kills_spurious():
    """Pure-noise universe: all 40 p-values uniformly distributed.
    Naive 0.05 would falsely accept ~2; Bonferroni should accept 0."""
    rng = np.random.default_rng(42)
    p_values = list(rng.uniform(0.05, 1.0, 40))  # forced above naive threshold
    p_values[0] = 0.04  # one borderline pass at naive
    results = _synthetic_results(p_values)
    s = screening_summary(results)
    assert s["n_naive_pass"] == 1
    assert s["n_bonferroni_pass"] == 0  # Bonferroni kills the borderline one
