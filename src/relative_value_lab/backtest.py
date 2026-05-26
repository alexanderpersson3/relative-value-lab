"""Event-driven backtest for a single pair-trading strategy.

What "event-driven" means here: we iterate day by day, decide actions on
day ``t`` using only information available through end-of-day ``t-1``,
execute trades at day-``t`` close prices, then mark-to-market. No
vectorised pandas tricks that secretly use day-``t`` data.

The state machine is simple:

    flat  ── signal=+1 ──>  long spread (long leg_a, short β·shares of leg_b)
    flat  ── signal=-1 ──>  short spread (short leg_a, long β·shares of leg_b)
    long  ── signal=0  ──>  exit (close both legs)
    long  ── signal=-1 ──>  flip (close, then open opposite)
    short ── signal=0/+1 ──> mirror image

Sizing: each leg sized to ``leg_notional`` (a configurable dollar
amount). The short leg uses ``β · leg_notional / price_short`` shares so
that the spread exposure equals one "spread-unit" of capital.

Equity: starts at ``initial_capital``; the spread positions don't tie up
all of it — think of it as the cash account that absorbs P&L and pays
costs. Daily P&L = (mark-to-market change in long leg) - (M2M change in
short leg) - (daily borrow on short leg). Trade entries/exits incur
transaction costs that come out of equity.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from .costs import ZERO_COSTS, CostModel

logger = logging.getLogger(__name__)


@dataclass
class Trade:
    """One round-trip pair trade (entry → exit or stop)."""

    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    direction: int  # +1 (long spread) or -1 (short spread)
    entry_price_a: float
    entry_price_b: float
    exit_price_a: float
    exit_price_b: float
    shares_a: float
    shares_b: float
    gross_pnl: float
    cost: float

    @property
    def net_pnl(self) -> float:
        return self.gross_pnl - self.cost

    @property
    def holding_days(self) -> int:
        return int((self.exit_date - self.entry_date).days)


@dataclass
class BacktestResult:
    """Everything the backtester emits."""

    equity: pd.Series              # daily equity curve, indexed by date
    position: pd.Series            # daily target position (-1/0/+1)
    cumulative_cost: pd.Series     # daily cumulative cost
    trades: List[Trade] = field(default_factory=list)
    initial_capital: float = 0.0

    @property
    def total_return(self) -> float:
        return self.equity.iloc[-1] / self.initial_capital - 1.0

    @property
    def total_cost(self) -> float:
        return float(self.cumulative_cost.iloc[-1])

    @property
    def n_trades(self) -> int:
        return len(self.trades)


# ---------------------------------------------------------------------------
# Backtester
# ---------------------------------------------------------------------------


def event_driven_backtest(
    prices: pd.DataFrame,
    signals: pd.Series,
    hedge_ratio: float,
    leg_a: str,
    leg_b: str,
    initial_capital: float = 1_000_000.0,
    leg_notional: float = 100_000.0,
    cost_model: Optional[CostModel] = None,
) -> BacktestResult:
    """Run the backtest day-by-day.

    Parameters
    ----------
    prices : DataFrame
        Two columns ``leg_a`` and ``leg_b``, indexed by date, in RAW
        (not log) price space.
    signals : Series
        Daily target position {-1, 0, +1} aligned to ``prices.index``.
    hedge_ratio : float
        β from the cointegration step, in log-price terms — the same
        β that was used to construct the spread / signal.
    initial_capital : float
        Starting equity (cash account).
    leg_notional : float
        Dollar exposure per leg per trade.
    cost_model : CostModel, optional
        If None, no costs are applied — used for the "before costs"
        comparison baseline.
    """
    if cost_model is None:
        cost_model = ZERO_COSTS

    df = prices[[leg_a, leg_b]].dropna()
    sig = signals.reindex(df.index).fillna(0).astype(int)

    n = len(df)
    equity = np.zeros(n)
    position_series = np.zeros(n, dtype=np.int8)
    cum_cost = np.zeros(n)
    trades: List[Trade] = []

    # Current open position state
    open_pos = 0
    open_shares_a = 0.0
    open_shares_b = 0.0
    open_entry_idx = -1
    open_entry_price_a = 0.0
    open_entry_price_b = 0.0
    open_entry_cost = 0.0

    cur_equity = initial_capital
    cur_cum_cost = 0.0
    prev_price_a = float(df[leg_a].iloc[0])
    prev_price_b = float(df[leg_b].iloc[0])

    def _open_position(idx: int, direction: int) -> None:
        nonlocal open_pos, open_shares_a, open_shares_b, open_entry_idx
        nonlocal open_entry_price_a, open_entry_price_b, open_entry_cost
        nonlocal cur_equity, cur_cum_cost
        price_a = float(df[leg_a].iloc[idx])
        price_b = float(df[leg_b].iloc[idx])
        shares_a = direction * leg_notional / price_a
        shares_b = -direction * hedge_ratio * leg_notional / price_b
        c = cost_model.trade_cost(shares_a, price_a) + cost_model.trade_cost(shares_b, price_b)
        open_pos = direction
        open_shares_a = shares_a
        open_shares_b = shares_b
        open_entry_idx = idx
        open_entry_price_a = price_a
        open_entry_price_b = price_b
        open_entry_cost = c
        cur_equity -= c
        cur_cum_cost += c

    def _close_position(idx: int) -> None:
        nonlocal open_pos, open_shares_a, open_shares_b, open_entry_idx
        nonlocal cur_equity, cur_cum_cost
        if open_pos == 0:
            return
        price_a = float(df[leg_a].iloc[idx])
        price_b = float(df[leg_b].iloc[idx])
        gross = (
            open_shares_a * (price_a - open_entry_price_a)
            + open_shares_b * (price_b - open_entry_price_b)
        )
        exit_cost = cost_model.trade_cost(open_shares_a, price_a) + cost_model.trade_cost(open_shares_b, price_b)
        total_cost_round_trip = open_entry_cost + exit_cost
        cur_equity -= exit_cost
        cur_cum_cost += exit_cost
        trades.append(
            Trade(
                entry_date=df.index[open_entry_idx],
                exit_date=df.index[idx],
                direction=open_pos,
                entry_price_a=open_entry_price_a,
                entry_price_b=open_entry_price_b,
                exit_price_a=price_a,
                exit_price_b=price_b,
                shares_a=open_shares_a,
                shares_b=open_shares_b,
                gross_pnl=gross,
                cost=total_cost_round_trip,
            )
        )
        open_pos = 0
        open_shares_a = 0.0
        open_shares_b = 0.0
        open_entry_idx = -1

    for i in range(n):
        price_a = float(df[leg_a].iloc[i])
        price_b = float(df[leg_b].iloc[i])
        target = int(sig.iloc[i])

        # Mark-to-market overnight P&L of existing position (skip day 0)
        if i > 0 and open_pos != 0:
            cur_equity += open_shares_a * (price_a - prev_price_a)
            cur_equity += open_shares_b * (price_b - prev_price_b)
            # Borrow charge on the short leg's notional (whichever leg is short)
            short_notional = 0.0
            if open_shares_a < 0:
                short_notional += abs(open_shares_a) * price_a
            if open_shares_b < 0:
                short_notional += abs(open_shares_b) * price_b
            borrow = cost_model.daily_borrow_cost(short_notional)
            cur_equity -= borrow
            cur_cum_cost += borrow

        # State transitions on the target signal
        if target != open_pos:
            if open_pos != 0:
                _close_position(i)
            if target != 0:
                _open_position(i, target)

        equity[i] = cur_equity
        position_series[i] = open_pos
        cum_cost[i] = cur_cum_cost
        prev_price_a = price_a
        prev_price_b = price_b

    # Force-close any position open at the end of the test for clean accounting
    if open_pos != 0:
        _close_position(n - 1)
        equity[n - 1] = cur_equity
        cum_cost[n - 1] = cur_cum_cost
        position_series[n - 1] = 0

    return BacktestResult(
        equity=pd.Series(equity, index=df.index, name="equity"),
        position=pd.Series(position_series, index=df.index, name="position"),
        cumulative_cost=pd.Series(cum_cost, index=df.index, name="cum_cost"),
        trades=trades,
        initial_capital=initial_capital,
    )
