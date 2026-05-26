"""Tests for the signals, costs, and backtester modules.

Hermetic — synthetic data only. Real-data backtests live in
test_integration_pairs.py (slow marker) which lands when the CLI ships.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from relative_value_lab.backtest import BacktestResult, event_driven_backtest, Trade
from relative_value_lab.costs import ZERO_COSTS, CostModel
from relative_value_lab.signals import (
    compute_rolling_zscore,
    compute_spread,
    generate_signals,
)


# ---------------------------------------------------------------------------
# Signals — spread
# ---------------------------------------------------------------------------


def _prices_df(a: list[float], b: list[float]) -> pd.DataFrame:
    idx = pd.bdate_range("2024-01-01", periods=len(a))
    return pd.DataFrame({"A": a, "B": b}, index=idx)


def test_spread_in_log_space_zero_when_a_equals_b():
    prices = _prices_df([100.0] * 10, [100.0] * 10)
    spread = compute_spread(prices, hedge_ratio=1.0, leg_a="A", leg_b="B")
    assert (spread.abs() < 1e-12).all()


def test_spread_in_linear_space_handles_use_log_false():
    prices = _prices_df([105.0] * 10, [100.0] * 10)
    spread = compute_spread(prices, hedge_ratio=1.0, leg_a="A", leg_b="B", use_log=False)
    assert (spread == 5.0).all()


# ---------------------------------------------------------------------------
# Signals — rolling z-score (the no-look-ahead test)
# ---------------------------------------------------------------------------


def test_rolling_zscore_has_nan_in_warmup_period():
    """Days before the rolling window is full have no z-score."""
    s = pd.Series(np.arange(100, dtype=float), index=pd.bdate_range("2024-01-01", periods=100))
    z = compute_rolling_zscore(s, lookback=20)
    # First 20 days are warmup (mean/std not defined yet); plus shift(1)
    # makes one more NaN. We assert: AT LEAST the first lookback days are NaN.
    assert z.iloc[:20].isna().all()
    # And from day 21+ we have valid z values
    assert z.iloc[25:].notna().all()


def test_rolling_zscore_does_not_leak_future_data():
    """The z-score at day t must NOT depend on any spread value at day t+1
    or later. (Today's spread is fair game — that's the value we'd act on.)

    Construct two series identical everywhere EXCEPT at day 50, where we
    swap in a wildly different value. The z-scores up through day 49 must
    be identical between the two series — proof that the day-50 spike
    didn't leak backward into earlier z values. Day-50 z legitimately
    differs (spread[50] is its own numerator), and day-51 onward also
    differs (day 50 is now in the rolling window of past data)."""
    rng = np.random.default_rng(0)
    base = pd.Series(rng.normal(0, 1, 100), index=pd.bdate_range("2024-01-01", periods=100))
    variant = base.copy()
    variant.iloc[50] = 50.0  # bizarre spike at day 50

    z_base = compute_rolling_zscore(base, lookback=20)
    z_variant = compute_rolling_zscore(variant, lookback=20)

    # Days 0-49: spike at day 50 hasn't entered z[t] in any way yet
    pd.testing.assert_series_equal(z_base.iloc[:50], z_variant.iloc[:50])
    # Day 50: z = (spread[50] - past_mean) / past_std — spread[50] differs, so z differs
    assert z_base.iloc[50] != z_variant.iloc[50]
    # Day 51+: day-50 spike is now in the rolling window
    assert z_base.iloc[51] != z_variant.iloc[51]


def test_rolling_zscore_correct_when_spread_jumps():
    """A spread that sits at 0 for 60 days and then jumps to 5σ should
    produce a z-score of ~5 the day AFTER the jump."""
    n = 100
    s = pd.Series([0.0] * n, index=pd.bdate_range("2024-01-01", periods=n))
    # Days 0-79: small noise, std≈1
    rng = np.random.default_rng(42)
    s.iloc[:80] = rng.normal(0, 1, 80)
    s.iloc[80] = 5.0  # 5σ jump
    z = compute_rolling_zscore(s, lookback=60)
    # At day 80, the rolling stats are computed on days 20-79 (excluding 80)
    # so z[80] = (5 - mean) / std ≈ 5 (mean≈0, std≈1)
    assert 3.0 < z.iloc[80] < 7.0


# ---------------------------------------------------------------------------
# Signals — state machine
# ---------------------------------------------------------------------------


def test_signals_entry_and_exit():
    z = pd.Series([0.0, 0.0, 2.5, 1.5, 0.3, 0.0, -2.5, -0.4, 0.0])
    sig = generate_signals(z, entry_z=2.0, exit_z=0.5, stop_z=3.5)
    assert list(sig) == [0, 0, -1, -1, 0, 0, 1, 0, 0]


def test_signals_stop_out():
    z = pd.Series([0.0, 2.5, 3.0, 4.0, 1.0, 0.0])
    sig = generate_signals(z, entry_z=2.0, exit_z=0.5, stop_z=3.5)
    # Enter short at day 1 (z=2.5), hold day 2 (z=3.0), stop out day 3 (z=4.0),
    # stay flat day 4 (z=1.0), flat day 5
    assert list(sig) == [0, -1, -1, 0, 0, 0]


def test_signals_threshold_validation():
    z = pd.Series([0.0, 1.0])
    with pytest.raises(ValueError, match="entry_z must be > exit_z"):
        generate_signals(z, entry_z=0.5, exit_z=2.0, stop_z=3.0)
    with pytest.raises(ValueError, match="stop_z must be > entry_z"):
        generate_signals(z, entry_z=2.0, exit_z=0.5, stop_z=1.0)


def test_signals_nan_forces_flat():
    z = pd.Series([np.nan, np.nan, 2.5, 1.0, np.nan, 0.0])
    sig = generate_signals(z)
    assert sig.iloc[0] == 0 and sig.iloc[1] == 0
    # NaN at day 4 forces flat, even though we're holding short
    assert sig.iloc[4] == 0


# ---------------------------------------------------------------------------
# Costs
# ---------------------------------------------------------------------------


def test_zero_cost_model_is_truly_zero():
    assert ZERO_COSTS.trade_cost(shares=1000, price=100) == 0
    assert ZERO_COSTS.daily_borrow_cost(short_notional=100_000) == 0


def test_trade_cost_spread_plus_commission():
    cm = CostModel(half_spread_bps=5, commission_per_share=0.005, min_commission_per_trade=0)
    # 1000 shares × $100 = $100k notional; spread = 0.05% = $50; commission = $5
    cost = cm.trade_cost(shares=1000, price=100.0)
    assert cost == pytest.approx(55.0)


def test_trade_cost_floor_min_commission():
    cm = CostModel(half_spread_bps=0, commission_per_share=0.0001, min_commission_per_trade=1.0)
    # 1 share × $10 = $10 notional; commission would be $0.0001; floor to $1
    cost = cm.trade_cost(shares=1, price=10.0)
    assert cost == 1.0


def test_trade_cost_sign_agnostic():
    cm = CostModel(half_spread_bps=5, commission_per_share=0.005, min_commission_per_trade=0)
    assert cm.trade_cost(shares=1000, price=100) == cm.trade_cost(shares=-1000, price=100)


def test_daily_borrow_cost_annualizes_correctly():
    cm = CostModel(borrow_bps_annual=252)  # 252 bps annual = exactly 1 bp/day
    daily = cm.daily_borrow_cost(short_notional=100_000)
    assert daily == pytest.approx(10.0)  # 1 bp on $100k = $10/day


# ---------------------------------------------------------------------------
# Backtest — engine basics
# ---------------------------------------------------------------------------


def _flat_synthetic_prices(n: int = 100, mean_a: float = 100, mean_b: float = 50) -> pd.DataFrame:
    """Prices that don't move at all — used to test cost-only behavior."""
    idx = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame({"A": [mean_a] * n, "B": [mean_b] * n}, index=idx)


def test_backtest_no_signals_returns_initial_capital():
    prices = _flat_synthetic_prices(100)
    signals = pd.Series(0, index=prices.index, dtype="int8")
    res = event_driven_backtest(
        prices, signals, hedge_ratio=1.0, leg_a="A", leg_b="B",
        initial_capital=1_000_000, cost_model=ZERO_COSTS,
    )
    assert isinstance(res, BacktestResult)
    assert res.equity.iloc[-1] == res.initial_capital
    assert res.n_trades == 0
    assert res.total_cost == 0


def test_backtest_one_trade_with_zero_costs_and_flat_prices_is_neutral():
    """Open a position then close it — with flat prices and zero costs,
    equity should end at initial_capital."""
    prices = _flat_synthetic_prices(20)
    signals = pd.Series([0] * 5 + [1] * 10 + [0] * 5, index=prices.index, dtype="int8")
    res = event_driven_backtest(
        prices, signals, hedge_ratio=1.0, leg_a="A", leg_b="B",
        initial_capital=1_000_000, cost_model=ZERO_COSTS,
    )
    assert res.equity.iloc[-1] == pytest.approx(res.initial_capital)
    assert res.n_trades == 1


def test_backtest_cost_only_strategy_loses_money_with_costs():
    """With realistic costs and flat prices, churning trades should lose
    money. Quantifies the cost drag for the README's 'before/after costs'
    section."""
    prices = _flat_synthetic_prices(60)
    # Alternate enter/exit every 10 days
    signals = pd.Series([0] * 10 + [1] * 5 + [0] * 5 + [1] * 5 + [0] * 5 + [-1] * 5 + [0] * 25,
                        index=prices.index, dtype="int8")
    cm = CostModel(half_spread_bps=5, commission_per_share=0.005, borrow_bps_annual=30)
    res = event_driven_backtest(prices, signals, hedge_ratio=1.0, leg_a="A", leg_b="B",
                                 initial_capital=1_000_000, cost_model=cm)
    assert res.equity.iloc[-1] < res.initial_capital
    assert res.total_cost > 0


def test_backtest_mean_reverting_spread_profitable_before_costs():
    """Build a synthetic mean-reverting spread; trade it perfectly; check
    that we make money in the zero-cost case."""
    n = 200
    idx = pd.bdate_range("2024-01-01", periods=n)
    rng = np.random.default_rng(7)
    # leg_a follows leg_b plus a strong OU process
    shocks_b = 100 + rng.normal(0, 0.5, n).cumsum()  # I(1)
    eps = np.zeros(n)
    for t in range(1, n):
        eps[t] = 0.85 * eps[t - 1] + rng.normal(0, 0.5)  # strong mean-reversion
    leg_a = shocks_b + eps  # base levels equal to enable hedge_ratio=1.0
    leg_b = shocks_b
    prices = pd.DataFrame({"A": leg_a, "B": leg_b}, index=idx)
    spread = compute_spread(prices, hedge_ratio=1.0, leg_a="A", leg_b="B", use_log=False)
    z = compute_rolling_zscore(spread, lookback=40)
    sig = generate_signals(z, entry_z=1.5, exit_z=0.2, stop_z=4.0)
    res = event_driven_backtest(prices, sig, hedge_ratio=1.0, leg_a="A", leg_b="B",
                                 initial_capital=1_000_000, leg_notional=100_000,
                                 cost_model=ZERO_COSTS)
    # Should generate trades AND make money on a strongly mean-reverting spread
    assert res.n_trades >= 3
    assert res.equity.iloc[-1] > res.initial_capital


def test_backtest_closes_open_position_at_end():
    """Equity at the last bar must reflect a fully-closed P&L for clean accounting."""
    prices = _flat_synthetic_prices(20)
    # Enter on day 5, never exit via signal
    signals = pd.Series([0] * 5 + [1] * 15, index=prices.index, dtype="int8")
    res = event_driven_backtest(prices, signals, hedge_ratio=1.0, leg_a="A", leg_b="B",
                                 initial_capital=1_000_000, cost_model=ZERO_COSTS)
    # We should still see 1 trade in the log even though signal stays at +1
    assert res.n_trades == 1
    assert res.trades[0].exit_date == prices.index[-1]
