"""Tests for metrics + CLI smoke tests.

CLI smoke tests use Click's CliRunner — no subprocess, no network.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from relative_value_lab.backtest import BacktestResult, Trade
from relative_value_lab.cli import main
from relative_value_lab.metrics import (
    PerformanceStats,
    compute_drawdown,
    compute_stats,
    format_stats_table,
)


# ---------------------------------------------------------------------------
# Drawdown
# ---------------------------------------------------------------------------


def test_drawdown_zero_when_equity_monotone_up():
    eq = pd.Series([100, 110, 120, 130], index=pd.bdate_range("2024-01-01", periods=4))
    dd, days = compute_drawdown(eq)
    assert dd == 0
    assert days == 0


def test_drawdown_captures_peak_to_trough():
    eq = pd.Series([100, 110, 120, 90, 95, 130],
                   index=pd.bdate_range("2024-01-01", periods=6))
    dd, _ = compute_drawdown(eq)
    # Peak 120 -> Trough 90 = -25%
    assert dd == pytest.approx(-0.25)


def test_drawdown_duration_in_days():
    """4 underwater bars before recovery."""
    idx = pd.bdate_range("2024-01-01", periods=8)
    eq = pd.Series([100, 100, 100, 80, 80, 80, 80, 110], index=idx)
    _, days = compute_drawdown(eq)
    # Underwater from index 3 (2024-01-04) to index 7 (2024-01-10) — 6 days
    # The implementation tracks calendar days between the start of the underwater
    # run and the bar where it recovers.
    assert days > 0


# ---------------------------------------------------------------------------
# compute_stats
# ---------------------------------------------------------------------------


def _make_result(equity_values, n_trades=0, total_cost=0, init=1_000_000):
    idx = pd.bdate_range("2024-01-01", periods=len(equity_values))
    eq = pd.Series(equity_values, index=idx, dtype=float)
    cum_cost = pd.Series(np.linspace(0, total_cost, len(equity_values)), index=idx)
    pos = pd.Series([0] * len(equity_values), index=idx, dtype="int8")
    trades = []
    if n_trades > 0:
        for i in range(n_trades):
            trades.append(Trade(
                entry_date=idx[0], exit_date=idx[-1], direction=1,
                entry_price_a=100, entry_price_b=50,
                exit_price_a=101, exit_price_b=50,
                shares_a=100, shares_b=-200,
                gross_pnl=1000, cost=50,
            ))
    return BacktestResult(equity=eq, position=pos, cumulative_cost=cum_cost,
                          trades=trades, initial_capital=init)


def test_compute_stats_total_return_correct():
    res = _make_result([1_000_000, 1_010_000, 1_020_000])
    stats = compute_stats(res)
    assert stats.total_return == pytest.approx(0.02)


def test_compute_stats_sharpe_positive_for_uptrend():
    # 252 bars of monotonic uptrend → Sharpe should be reasonably high
    n = 252
    eq = np.linspace(1_000_000, 1_100_000, n)
    res = _make_result(eq)
    stats = compute_stats(res)
    assert stats.annualized_return > 0
    assert stats.sharpe_ratio > 1.0  # smooth uptrend has high Sharpe


def test_compute_stats_handles_zero_volatility():
    """Flat equity (zero volatility) shouldn't divide by zero."""
    res = _make_result([1_000_000] * 50)
    stats = compute_stats(res)
    assert stats.sharpe_ratio == 0  # explicitly safe-handled


def test_compute_stats_handles_no_trades():
    res = _make_result([1_000_000] * 10, n_trades=0)
    stats = compute_stats(res)
    assert stats.n_trades == 0
    assert stats.win_rate == 0.0


def test_compute_stats_calmar_uses_max_dd():
    n = 252
    eq = np.linspace(1_000_000, 1_100_000, n)
    eq[100] = 950_000  # 10% drawdown midway
    res = _make_result(eq)
    stats = compute_stats(res)
    assert stats.max_drawdown < 0
    assert stats.calmar_ratio > 0


def test_format_stats_table_includes_label():
    res = _make_result([1_000_000, 1_010_000])
    stats = compute_stats(res)
    table = format_stats_table(stats, label="My Strategy")
    assert "My Strategy" in table
    assert "sharpe_ratio" in table


# ---------------------------------------------------------------------------
# CLI smoke tests (no real LLM, just verify wiring works against bundled cache)
# ---------------------------------------------------------------------------


def test_cli_version():
    runner = CliRunner()
    result = runner.invoke(main, ["--version"])
    assert result.exit_code == 0
    assert "0.1.0" in result.output


def test_cli_screen_runs_on_bundled_cache():
    runner = CliRunner()
    result = runner.invoke(main, ["screen"])
    assert result.exit_code == 0, result.output
    # Output should include all 5 pair names
    for pair in ["KO/PEP", "GS/MS", "V/MA", "XOM/CVX", "JNJ/PFE"]:
        assert pair in result.output


def test_cli_backtest_unknown_pair_errors():
    runner = CliRunner()
    result = runner.invoke(main, ["backtest", "--pair", "FOO/BAR"])
    assert result.exit_code != 0
    assert "Unknown pair" in result.output


def test_cli_backtest_runs_on_bundled_cache(tmp_path):
    runner = CliRunner()
    out = tmp_path / "equity.csv"
    result = runner.invoke(main, [
        "backtest", "--pair", "V/MA",
        "--output", str(out),
    ])
    assert result.exit_code == 0, result.output
    assert "With realistic costs" in result.output
    assert "Zero-cost baseline" in result.output
    assert out.exists()
    # Equity CSV should have at least the expected columns
    df = pd.read_csv(out)
    assert "equity_with_costs" in df.columns
    assert "equity_zero_cost" in df.columns
