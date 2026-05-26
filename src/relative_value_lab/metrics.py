"""Performance metrics for a backtest run.

Standard buy-side risk/return reporting — annualised return, annualised
volatility, Sharpe, max drawdown and its duration, Calmar, plus trade-
level stats (win rate, avg P&L, holding period).

Cost drag is computed against a zero-cost rerun (set up by the CLI),
not estimated from inside the costed run — keeps the math honest.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .backtest import BacktestResult
from .costs import TRADING_DAYS_PER_YEAR


@dataclass
class PerformanceStats:
    """Headline numbers for one strategy run."""

    total_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    max_drawdown: float            # negative number, e.g. -0.05 for 5% DD
    max_drawdown_duration_days: int
    calmar_ratio: float
    n_trades: int
    win_rate: float
    avg_trade_pnl: float
    avg_holding_days: float
    total_cost: float
    initial_capital: float

    def as_dict(self) -> dict:
        return {
            "total_return_pct": round(self.total_return * 100, 3),
            "annualized_return_pct": round(self.annualized_return * 100, 3),
            "annualized_volatility_pct": round(self.annualized_volatility * 100, 3),
            "sharpe_ratio": round(self.sharpe_ratio, 3),
            "max_drawdown_pct": round(self.max_drawdown * 100, 3),
            "max_drawdown_duration_days": self.max_drawdown_duration_days,
            "calmar_ratio": round(self.calmar_ratio, 3),
            "n_trades": self.n_trades,
            "win_rate_pct": round(self.win_rate * 100, 1),
            "avg_trade_pnl": round(self.avg_trade_pnl, 2),
            "avg_holding_days": round(self.avg_holding_days, 1),
            "total_cost": round(self.total_cost, 2),
            "initial_capital": self.initial_capital,
        }


def compute_drawdown(equity: pd.Series) -> tuple[float, int]:
    """Return (max_drawdown_pct, max_drawdown_duration_in_calendar_days).

    Drawdown is the percent decline from the running peak. Duration is the
    longest stretch (in days) during which equity was below a prior peak.
    """
    if equity.empty:
        return 0.0, 0

    running_peak = equity.cummax()
    dd = (equity / running_peak) - 1.0
    max_dd = float(dd.min())

    # Duration of the deepest underwater stretch:
    # mark each bar with whether it's underwater (below running peak)
    under = equity < running_peak
    if not under.any():
        return max_dd, 0

    # Walk through and find the longest contiguous "underwater" run
    longest = 0
    cur_start: Optional[pd.Timestamp] = None
    longest_start: Optional[pd.Timestamp] = None
    longest_end: Optional[pd.Timestamp] = None
    for ts, u in under.items():
        if u and cur_start is None:
            cur_start = ts
        elif not u and cur_start is not None:
            run_days = int((ts - cur_start).days)
            if run_days > longest:
                longest = run_days
                longest_start = cur_start
                longest_end = ts
            cur_start = None
    # Tail run (if still underwater at end)
    if cur_start is not None:
        run_days = int((equity.index[-1] - cur_start).days)
        if run_days > longest:
            longest = run_days
    return max_dd, longest


def _annualized_return(equity: pd.Series, trading_days_per_year: int) -> float:
    if equity.empty:
        return 0.0
    total_ret = equity.iloc[-1] / equity.iloc[0] - 1.0
    n_days = len(equity)
    if n_days < 2:
        return 0.0
    years = n_days / trading_days_per_year
    return (1.0 + total_ret) ** (1.0 / years) - 1.0


def _annualized_vol(equity: pd.Series, trading_days_per_year: int) -> float:
    if len(equity) < 2:
        return 0.0
    daily_ret = equity.pct_change().dropna()
    return float(daily_ret.std() * np.sqrt(trading_days_per_year))


def compute_stats(
    result: BacktestResult,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
    risk_free_rate: float = 0.0,
) -> PerformanceStats:
    """Compute headline performance stats for a :class:`BacktestResult`."""
    equity = result.equity
    if equity.empty:
        raise ValueError("Empty equity series — nothing to summarize")

    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    ann_ret = _annualized_return(equity, trading_days_per_year)
    ann_vol = _annualized_vol(equity, trading_days_per_year)
    excess_return = ann_ret - risk_free_rate
    sharpe = excess_return / ann_vol if ann_vol > 0 else 0.0
    max_dd, dd_days = compute_drawdown(equity)
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0.0

    trades = result.trades
    n_trades = len(trades)
    if n_trades > 0:
        net_pnls = np.array([t.net_pnl for t in trades])
        win_rate = float((net_pnls > 0).mean())
        avg_pnl = float(net_pnls.mean())
        avg_holding = float(np.mean([t.holding_days for t in trades]))
    else:
        win_rate = 0.0
        avg_pnl = 0.0
        avg_holding = 0.0

    return PerformanceStats(
        total_return=total_return,
        annualized_return=ann_ret,
        annualized_volatility=ann_vol,
        sharpe_ratio=sharpe,
        max_drawdown=max_dd,
        max_drawdown_duration_days=dd_days,
        calmar_ratio=calmar,
        n_trades=n_trades,
        win_rate=win_rate,
        avg_trade_pnl=avg_pnl,
        avg_holding_days=avg_holding,
        total_cost=result.total_cost,
        initial_capital=result.initial_capital,
    )


def format_stats_table(stats: PerformanceStats, label: str = "") -> str:
    """Pretty-print stats for the CLI."""
    lines = []
    if label:
        lines.append(f"# {label}")
    d = stats.as_dict()
    width = max(len(k) for k in d) + 2
    for k, v in d.items():
        lines.append(f"  {k:<{width}}  {v}")
    return "\n".join(lines)
