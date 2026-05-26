"""Spread + z-score signal generation for a cointegrated pair.

Math in one paragraph: given log-prices ``p_a, p_b`` and the hedge ratio
``β`` from the cointegration step, the spread is

    s_t = p_a,t - β · p_b,t

If the pair is cointegrated, ``s`` is stationary (mean-reverting). The
strategy enters when ``s`` is far from its rolling mean — long spread
(buy A, short β units of B) when ``s`` is unusually LOW (z << 0), short
spread when ``s`` is unusually HIGH (z >> 0). Exit when ``s`` reverts
toward the mean. Stop out if it diverges further than a regime change
would normally produce.

CRITICAL — no look-ahead: the rolling mean/std at day ``t`` is computed
over days ``[t-N, t-1]``, NOT ``[t-N+1, t]``. We shift the rolling stats
by 1 day before computing z. This is the boring detail most weekend-
project backtests get wrong.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_LOOKBACK = 60          # ~3 trading months
DEFAULT_ENTRY_Z = 2.0
DEFAULT_EXIT_Z = 0.5
DEFAULT_STOP_Z = 3.5


def compute_spread(
    prices: pd.DataFrame,
    hedge_ratio: float,
    leg_a: str,
    leg_b: str,
    use_log: bool = True,
) -> pd.Series:
    """Construct the linear cointegration spread ``p_a - β · p_b``.

    ``use_log=True`` (default) applies ``log()`` to each leg first — the
    cointegration step typically operates on log prices, so the same
    convention here keeps β consistent.
    """
    if use_log:
        a = np.log(prices[leg_a])
        b = np.log(prices[leg_b])
    else:
        a = prices[leg_a]
        b = prices[leg_b]
    return (a - hedge_ratio * b).rename("spread")


def compute_rolling_zscore(
    spread: pd.Series,
    lookback: int = DEFAULT_LOOKBACK,
) -> pd.Series:
    """Return the no-look-ahead rolling z-score.

    z_t = (s_t - mean(s_{t-N..t-1})) / std(s_{t-N..t-1})

    The ``.shift(1)`` after each rolling stat is what enforces the
    no-look-ahead. Without it, the rolling window includes ``s_t`` itself,
    which leaks the very value we want to trade on.
    """
    rolling_mean = spread.rolling(window=lookback).mean().shift(1)
    rolling_std = spread.rolling(window=lookback).std().shift(1)
    # Guard against zero-std warmup periods (they emit NaN here, which is
    # what we want — no z = no trading signal)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (spread - rolling_mean) / rolling_std
    return z.rename("zscore")


def generate_signals(
    zscore: pd.Series,
    entry_z: float = DEFAULT_ENTRY_Z,
    exit_z: float = DEFAULT_EXIT_Z,
    stop_z: float = DEFAULT_STOP_Z,
) -> pd.Series:
    """Return per-day target position: -1, 0, or +1.

    State machine, in plain English:

    * ``+1`` (long spread): we expect ``s`` to rise back toward the mean.
      Entered when ``z <= -entry_z``; exited when ``z >= -exit_z``;
      stopped if ``z <= -stop_z`` (regime change — get out, don't
      keep adding).
    * ``-1`` (short spread): mirror image; entered when ``z >= entry_z``;
      exited when ``z <= exit_z``; stopped if ``z >= stop_z``.
    * ``0`` (flat): default. Also forced when NaN z (warmup period).

    Returns a Series of int8 aligned to ``zscore``'s index.
    """
    if entry_z <= exit_z:
        raise ValueError("entry_z must be > exit_z (e.g., entry=2.0, exit=0.5)")
    if stop_z <= entry_z:
        raise ValueError("stop_z must be > entry_z (e.g., stop=3.5, entry=2.0)")

    position = 0
    out = np.zeros(len(zscore), dtype=np.int8)

    z_arr = zscore.to_numpy()
    for i, z in enumerate(z_arr):
        if np.isnan(z):
            position = 0
        elif position == 0:
            if z <= -entry_z:
                position = 1
            elif z >= entry_z:
                position = -1
        elif position == 1:  # long spread
            if z <= -stop_z:
                position = 0  # stop out — regime change
            elif z >= -exit_z:
                position = 0  # mean reverted — take profit
        elif position == -1:  # short spread
            if z >= stop_z:
                position = 0
            elif z <= exit_z:
                position = 0
        out[i] = position

    return pd.Series(out, index=zscore.index, name="position", dtype="int8")
