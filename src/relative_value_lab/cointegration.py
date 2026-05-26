"""Engle-Granger cointegration test for a single pair.

Theory in one paragraph: two integrated-of-order-1 (I(1)) price series
``y`` and ``x`` are *cointegrated* if some linear combination
``y - β·x`` is stationary (I(0)). The Engle-Granger procedure:

1. Estimate ``β`` via OLS regression of ``y`` on ``x`` (a constant is
   included; that's α).
2. Form the residual series ``ε = y - α - β·x``.
3. Test the residuals for a unit root with an augmented Dickey-Fuller
   (ADF) test. Rejection of the unit-root null (p < threshold) means
   the residuals are stationary, hence ``y`` and ``x`` are cointegrated.

The pair direction matters: regressing ``y on x`` vs. ``x on y`` gives
different residual series and different ADF p-values. Convention here:
re-fit both directions, return the one with the *lower* p-value, and
record which leg is the dependent variable. This is the standard
robustness trick for pairs work (see Gatev et al.).

Returns a structured :class:`CointegrationResult` with everything needed
to construct a signal downstream — the hedge ratio, the residual series,
and the test statistics.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

DEFAULT_P_THRESHOLD = 0.05


@dataclass
class CointegrationResult:
    """Outcome of an Engle-Granger test on one pair.

    ``hedge_ratio`` (β) is in *log-price terms* if the inputs were log prices;
    callers must be consistent. The :class:`~.residuals` series has the same
    index as the input prices.

    ``is_cointegrated`` is the simple p-value < threshold check; if you need
    a different threshold (e.g. 0.10 for exploratory screening), set
    ``p_threshold`` explicitly when calling :func:`engle_granger_test`.
    """

    dependent: str  # name of the leg on the LHS of the regression
    independent: str  # name of the leg on the RHS
    alpha: float
    hedge_ratio: float  # β
    residuals: pd.Series
    adf_statistic: float
    adf_pvalue: float
    adf_critical_values: dict[str, float]
    p_threshold: float
    n_obs: int

    @property
    def is_cointegrated(self) -> bool:
        return self.adf_pvalue < self.p_threshold


def _ols_fit(y: pd.Series, x: pd.Series) -> tuple[float, float, pd.Series]:
    """Fit y = α + β·x via OLS. Returns (alpha, beta, residuals)."""
    # Drop rows where either side is NaN; align indices.
    df = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    n = len(df)
    if n < 30:
        raise ValueError(f"Need at least 30 paired observations; got {n}")
    x_vals = df["x"].to_numpy()
    y_vals = df["y"].to_numpy()
    x_mean = x_vals.mean()
    y_mean = y_vals.mean()
    cov_xy = ((x_vals - x_mean) * (y_vals - y_mean)).sum()
    var_x = ((x_vals - x_mean) ** 2).sum()
    if var_x == 0:
        raise ValueError("Independent series has zero variance — cannot fit OLS")
    beta = cov_xy / var_x
    alpha = y_mean - beta * x_mean
    residuals = pd.Series(y_vals - alpha - beta * x_vals, index=df.index)
    return alpha, beta, residuals


def _run_adf(residuals: pd.Series) -> tuple[float, float, dict[str, float]]:
    """Run augmented Dickey-Fuller; suppress statsmodels FutureWarnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # autolag='AIC' chooses lag order automatically; regression='c' includes
        # a constant (residuals from OLS-with-intercept should be mean-zero,
        # but 'c' is the safest default).
        stat, pvalue, _used_lag, _nobs, crit_vals, _icbest = adfuller(
            residuals.dropna().to_numpy(),
            autolag="AIC",
            regression="c",
        )
    return float(stat), float(pvalue), {k: float(v) for k, v in crit_vals.items()}


def _fit_single_direction(
    y: pd.Series,
    x: pd.Series,
    y_name: str,
    x_name: str,
    p_threshold: float,
) -> CointegrationResult:
    alpha, beta, resid = _ols_fit(y, x)
    stat, pvalue, crit_vals = _run_adf(resid)
    return CointegrationResult(
        dependent=y_name,
        independent=x_name,
        alpha=alpha,
        hedge_ratio=beta,
        residuals=resid,
        adf_statistic=stat,
        adf_pvalue=pvalue,
        adf_critical_values=crit_vals,
        p_threshold=p_threshold,
        n_obs=len(resid),
    )


def engle_granger_test(
    leg_a: pd.Series,
    leg_b: pd.Series,
    leg_a_name: str = "A",
    leg_b_name: str = "B",
    p_threshold: float = DEFAULT_P_THRESHOLD,
    bidirectional: bool = True,
) -> CointegrationResult:
    """Engle-Granger test on a pair.

    Fits both ``leg_a ~ leg_b`` and ``leg_b ~ leg_a`` (when ``bidirectional``
    is True, the default) and returns the direction with the lower
    ADF p-value — the standard robustness check, since OLS asymmetry
    can hide a real cointegrating relationship behind a noisy fit.

    Parameters
    ----------
    leg_a, leg_b : pd.Series
        Price series (typically log prices). Must share a date index; NaNs
        in either series drop the row from the fit.
    leg_a_name, leg_b_name : str
        Used for labelling ``dependent`` / ``independent`` in the result.
    p_threshold : float
        Significance threshold for ``is_cointegrated``. Default 0.05.
    bidirectional : bool
        If False, only fit ``leg_a ~ leg_b``.
    """
    forward = _fit_single_direction(leg_a, leg_b, leg_a_name, leg_b_name, p_threshold)
    if not bidirectional:
        return forward
    reverse = _fit_single_direction(leg_b, leg_a, leg_b_name, leg_a_name, p_threshold)
    return forward if forward.adf_pvalue <= reverse.adf_pvalue else reverse
