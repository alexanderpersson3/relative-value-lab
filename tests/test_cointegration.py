"""Tests for the Engle-Granger cointegration module.

Hermetic: every test uses synthetic series generated with a seeded RNG so
the ADF p-values are deterministic across runs. We construct:

* A genuinely cointegrated pair (residual is mean-reverting OU process) —
  should yield p < 0.05.
* A spurious (independent random walks) pair — should yield p > 0.10.

The point is to demonstrate the screen *distinguishes* the two, not to
hard-code a magic p-value (which would be too fragile to RNG state).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from relative_value_lab.cointegration import (
    DEFAULT_P_THRESHOLD,
    CointegrationResult,
    engle_granger_test,
)


# ---------------------------------------------------------------------------
# Synthetic data builders
# ---------------------------------------------------------------------------


def _dates(n: int) -> pd.DatetimeIndex:
    return pd.bdate_range("2020-01-01", periods=n)


def _cointegrated_pair(n: int = 500, seed: int = 42) -> tuple[pd.Series, pd.Series]:
    """Generate a cointegrated pair.

    leg_b is a random walk; leg_a follows leg_b with a stationary OU-noise
    residual. The true hedge ratio is ~1.0; the spread (leg_a - leg_b)
    mean-reverts.
    """
    rng = np.random.default_rng(seed)
    shocks_b = rng.normal(0, 1, n).cumsum()  # I(1)
    # OU process for the spread: ε_t = (1-θ)·ε_{t-1} + σ·z_t
    theta = 0.15
    eps = np.zeros(n)
    for t in range(1, n):
        eps[t] = (1 - theta) * eps[t - 1] + rng.normal(0, 0.5)
    leg_a = 100 + shocks_b + eps
    leg_b = 100 + shocks_b
    idx = _dates(n)
    return pd.Series(leg_a, index=idx, name="A"), pd.Series(leg_b, index=idx, name="B")


def _independent_random_walks(n: int = 500, seed: int = 42) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    a = 100 + rng.normal(0, 1, n).cumsum()
    b = 100 + rng.normal(0, 1, n).cumsum()
    idx = _dates(n)
    return pd.Series(a, index=idx, name="A"), pd.Series(b, index=idx, name="B")


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_engle_granger_detects_cointegration():
    leg_a, leg_b = _cointegrated_pair(n=500, seed=42)
    result = engle_granger_test(leg_a, leg_b, leg_a_name="A", leg_b_name="B")
    assert isinstance(result, CointegrationResult)
    assert result.is_cointegrated is True
    assert result.adf_pvalue < DEFAULT_P_THRESHOLD


def test_engle_granger_rejects_independent_random_walks():
    """Independent random walks should not pass the cointegration screen.
    We pick a seed (seed=0) where ADF cleanly rejects in BOTH directions;
    finite-sample ADF can spuriously detect on adversarial seeds
    (see test_known_spurious_cointegration_with_seed_42 below)."""
    leg_a, leg_b = _independent_random_walks(n=500, seed=0)
    result = engle_granger_test(leg_a, leg_b, leg_a_name="A", leg_b_name="B")
    assert result.is_cointegrated is False
    assert result.adf_pvalue > 0.10


def test_known_spurious_cointegration_with_seed_42():
    """Documented limitation: ADF's finite-sample size distortion lets some
    independent random walks 'pass' the test. This is the classic Granger
    & Newbold (1974) spurious regression result manifesting at the ADF
    layer — a real-world reason why a single low p-value alone isn't
    sufficient evidence of cointegration. Production screening should
    layer additional checks (rolling-window stability, half-life sanity,
    Johansen as a second opinion).

    Pinning this behavior so a future ADF library change doesn't silently
    move the demo's failure-mode story."""
    leg_a, leg_b = _independent_random_walks(n=500, seed=42)
    result = engle_granger_test(leg_a, leg_b, bidirectional=False)
    assert result.adf_pvalue < 0.05  # spuriously low — the very thing we warn about
    # Bidirectional makes this even worse (Type I doubles)
    bidi = engle_granger_test(leg_a, leg_b, bidirectional=True)
    assert bidi.adf_pvalue <= result.adf_pvalue


def test_hedge_ratio_is_close_to_true_value_for_synthetic_data():
    """True hedge ratio in the synthetic data is exactly 1.0; the OLS
    estimate over 500 obs should land within ±0.05."""
    leg_a, leg_b = _cointegrated_pair(n=500, seed=42)
    result = engle_granger_test(leg_a, leg_b, leg_a_name="A", leg_b_name="B")
    assert abs(result.hedge_ratio - 1.0) < 0.05


def test_residuals_have_input_index():
    leg_a, leg_b = _cointegrated_pair(n=300, seed=7)
    result = engle_granger_test(leg_a, leg_b)
    # All residual index values appear in the input index
    assert result.residuals.index.equals(leg_a.index)
    # And the residuals are roughly mean-zero (intercept removed)
    assert abs(result.residuals.mean()) < 0.5


# ---------------------------------------------------------------------------
# Direction selection (bidirectional flag)
# ---------------------------------------------------------------------------


def test_bidirectional_picks_lower_pvalue():
    """When both directions yield valid fits, the function returns the one
    with the smaller ADF p-value (the more cointegration-supporting
    direction)."""
    leg_a, leg_b = _cointegrated_pair(n=500, seed=42)
    bidi = engle_granger_test(leg_a, leg_b, leg_a_name="A", leg_b_name="B", bidirectional=True)
    fwd = engle_granger_test(leg_a, leg_b, leg_a_name="A", leg_b_name="B", bidirectional=False)
    rev = engle_granger_test(leg_b, leg_a, leg_a_name="B", leg_b_name="A", bidirectional=False)
    assert bidi.adf_pvalue == min(fwd.adf_pvalue, rev.adf_pvalue)


def test_unidirectional_returns_specified_direction():
    leg_a, leg_b = _cointegrated_pair(n=500, seed=42)
    res = engle_granger_test(leg_a, leg_b, leg_a_name="A", leg_b_name="B", bidirectional=False)
    assert res.dependent == "A"
    assert res.independent == "B"


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_too_few_observations_raises():
    leg_a, leg_b = _cointegrated_pair(n=25, seed=1)
    with pytest.raises(ValueError, match="at least 30"):
        engle_granger_test(leg_a, leg_b)


def test_nans_are_dropped_pairwise():
    leg_a, leg_b = _cointegrated_pair(n=500, seed=42)
    leg_a_with_nans = leg_a.copy()
    leg_a_with_nans.iloc[10:20] = np.nan
    # Test should still pass; NaN rows are dropped before OLS
    res = engle_granger_test(leg_a_with_nans, leg_b)
    assert res.n_obs <= len(leg_a) - 10
    assert res.is_cointegrated


def test_zero_variance_independent_raises():
    n = 100
    leg_a = pd.Series(np.arange(n, dtype=float), index=_dates(n))
    leg_b = pd.Series(np.full(n, 50.0), index=_dates(n))  # constant
    with pytest.raises(ValueError, match="zero variance"):
        engle_granger_test(leg_a, leg_b, bidirectional=False)


# ---------------------------------------------------------------------------
# Threshold customization
# ---------------------------------------------------------------------------


def test_custom_threshold_affects_is_cointegrated_only():
    """Use seed=0 — a non-spurious case where strict thresholds reject."""
    leg_a, leg_b = _independent_random_walks(n=500, seed=0)
    strict = engle_granger_test(leg_a, leg_b, p_threshold=0.05)
    lax = engle_granger_test(leg_a, leg_b, p_threshold=0.999)
    assert strict.adf_pvalue == lax.adf_pvalue  # same fit, different threshold
    assert not strict.is_cointegrated
    assert lax.is_cointegrated
