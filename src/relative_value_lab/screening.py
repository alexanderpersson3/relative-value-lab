"""Multiple-testing-corrected cointegration screening.

When you test N candidate pairs at the naive p<0.05 threshold, you expect
N·0.05 false positives under the null. Running 15 pair tests gives an
expected 0.75 spurious "cointegrations" from chance alone. Without
correcting for this you are cherry-picking — a Lynx-style quant reviewer
will (correctly) reject the screen on multiple-testing grounds.

This module ships two standard corrections:

* :func:`bonferroni_threshold` — control family-wise error rate (FWER) at
  ``alpha`` by tightening each test's threshold to ``alpha / N``.
  Conservative; if any of the N tests would have rejected under FWER
  control, you're confident no individual rejection is spurious.
* :func:`benjamini_hochberg_threshold` — control false discovery rate
  (FDR) at ``q``. Less conservative than Bonferroni; the right default
  when you want to accept some false positives in exchange for fewer
  false negatives. Standard in finance / multi-asset screening.

The :func:`screen_universe` helper runs Engle-Granger on each pair in the
universe, returns a sorted DataFrame, and tags each row with both
correction verdicts so the reader can see which survive.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd

from .cointegration import engle_granger_test
from .data import PriceLoader
from .universe import Pair


# ---------------------------------------------------------------------------
# Multiple-testing corrections
# ---------------------------------------------------------------------------


def bonferroni_threshold(alpha: float, n_tests: int) -> float:
    """Bonferroni-corrected per-test threshold.

    Equivalent to alpha / N. Controls family-wise error rate at ``alpha``
    across ``n_tests`` simultaneous tests.

    >>> bonferroni_threshold(0.05, 20)
    0.0025
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if n_tests <= 0:
        raise ValueError("n_tests must be >= 1")
    return alpha / n_tests


def benjamini_hochberg_threshold(p_values: Iterable[float], q: float = 0.05) -> float:
    """Largest p-value that satisfies the Benjamini-Hochberg FDR criterion.

    Returns the cut-off p-value such that any test with p ≤ cut-off is
    declared a discovery at FDR level ``q``. Less conservative than
    Bonferroni: rejects more nulls in exchange for accepting a controlled
    fraction of false discoveries.

    If no p-value satisfies the criterion, returns 0.0 (reject nothing).

    Reference: Benjamini & Hochberg (1995), JRSS-B.
    """
    if not 0 < q < 1:
        raise ValueError("q must be in (0, 1)")
    p = np.sort(np.asarray(list(p_values), dtype=float))
    if len(p) == 0:
        return 0.0
    n = len(p)
    # i runs 1..n; the BH criterion is p_(i) <= (i/n) * q
    ranks = np.arange(1, n + 1)
    thresholds = (ranks / n) * q
    passing = p <= thresholds
    if not passing.any():
        return 0.0
    # Largest i for which the test passes; everything at or below that
    # i's p-value is a discovery
    largest_i = int(np.max(np.where(passing)[0]))
    return float(p[largest_i])


def expected_false_discoveries(n_tests: int, alpha: float = 0.05) -> float:
    """Expected number of spurious "discoveries" under the null at the
    naive (uncorrected) per-test threshold.

    >>> expected_false_discoveries(15, 0.05)
    0.75
    """
    return n_tests * alpha


# ---------------------------------------------------------------------------
# Universe screening
# ---------------------------------------------------------------------------


@dataclass
class ScreenedPair:
    """One row of a universe-screening result."""

    pair: Pair
    n_obs: int
    hedge_ratio: float
    adf_pvalue: float
    passes_naive: bool         # naive p < 0.05
    passes_bonferroni: bool    # p < alpha/N (FWER)
    passes_bh_fdr: bool        # p in BH discoveries at q=0.05 (FDR)


def screen_universe(
    pairs: List[Pair],
    loader: PriceLoader,
    start: str = "2021-01-01",
    end: str = "2024-12-31",
    alpha: float = 0.05,
    fdr_q: float = 0.05,
) -> List[ScreenedPair]:
    """Run Engle-Granger on every pair and tag with MT corrections.

    Pairs that fail to load (missing cache, no overlap) are silently
    excluded from the test count — i.e. they don't penalise the surviving
    pairs' Bonferroni threshold. If you want to count them as "tested",
    pre-validate the universe and remove failing pairs first.
    """
    # Pass 1: fit and collect p-values
    results: List[tuple[Pair, int, float, float]] = []
    for pair in pairs:
        try:
            df = loader.load_pair(pair, start=start, end=end)
        except Exception:
            continue
        log_a = np.log(df[pair.leg_a])
        log_b = np.log(df[pair.leg_b])
        r = engle_granger_test(log_a, log_b,
                                leg_a_name=pair.leg_a, leg_b_name=pair.leg_b)
        results.append((pair, r.n_obs, r.hedge_ratio, r.adf_pvalue))

    if not results:
        return []

    n_tests = len(results)
    bonf_thresh = bonferroni_threshold(alpha, n_tests)
    bh_thresh = benjamini_hochberg_threshold(
        [r[3] for r in results], q=fdr_q
    )

    out: List[ScreenedPair] = []
    for pair, n_obs, beta, p in results:
        out.append(
            ScreenedPair(
                pair=pair,
                n_obs=n_obs,
                hedge_ratio=beta,
                adf_pvalue=p,
                passes_naive=(p < alpha),
                passes_bonferroni=(p < bonf_thresh),
                passes_bh_fdr=(p <= bh_thresh and bh_thresh > 0),
            )
        )
    # Sort by p-value ascending for readability
    out.sort(key=lambda r: r.adf_pvalue)
    return out


def screening_summary(results: List[ScreenedPair], alpha: float = 0.05) -> dict:
    """Headline numbers for the README + CLI output."""
    n = len(results)
    if n == 0:
        return {"n_tests": 0}
    bonf_thresh = bonferroni_threshold(alpha, n)
    bh_thresh = benjamini_hochberg_threshold([r.adf_pvalue for r in results], q=alpha)
    return {
        "n_tests": n,
        "alpha": alpha,
        "expected_false_positives_naive": expected_false_discoveries(n, alpha),
        "bonferroni_threshold": bonf_thresh,
        "bh_fdr_threshold": bh_thresh,
        "n_naive_pass": sum(1 for r in results if r.passes_naive),
        "n_bonferroni_pass": sum(1 for r in results if r.passes_bonferroni),
        "n_bh_pass": sum(1 for r in results if r.passes_bh_fdr),
    }


def format_summary_table(results: List[ScreenedPair], alpha: float = 0.05) -> str:
    """Pretty-print the screened-universe table for CLI output."""
    s = screening_summary(results, alpha=alpha)
    if s["n_tests"] == 0:
        return "No pairs screened."
    lines = []
    lines.append(
        f"Universe sweep: N={s['n_tests']} pairs, α={alpha}. "
        f"Expected false positives under the null at naive α: "
        f"{s['expected_false_positives_naive']:.2f}."
    )
    lines.append(
        f"Bonferroni threshold (FWER {alpha}): "
        f"{s['bonferroni_threshold']:.4f}.  "
        f"BH threshold (FDR {alpha}): "
        f"{s['bh_fdr_threshold']:.4f}."
    )
    lines.append("")
    lines.append(f"{'Pair':<10}  {'n':>5}  {'β':>8}  {'ADF p':>8}  naive  bonf  BH")
    lines.append("-" * 60)
    for r in results:
        naive = "✓" if r.passes_naive else "✗"
        bonf = "✓" if r.passes_bonferroni else "✗"
        bh = "✓" if r.passes_bh_fdr else "✗"
        lines.append(
            f"{r.pair.name:<10}  {r.n_obs:>5}  {r.hedge_ratio:>8.4f}  "
            f"{r.adf_pvalue:>8.4f}    {naive}      {bonf}     {bh}"
        )
    lines.append("")
    lines.append(
        f"Survival: {s['n_naive_pass']}/{s['n_tests']} naive · "
        f"{s['n_bonferroni_pass']}/{s['n_tests']} Bonferroni-FWER · "
        f"{s['n_bh_pass']}/{s['n_tests']} BH-FDR"
    )
    return "\n".join(lines)
