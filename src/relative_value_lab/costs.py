"""Transaction-cost model for the backtester.

Three components stack into the per-trade cost:

* **Spread (bid-ask half-spread).** Charged on every share traded, on both
  entry and exit. For US large-cap equities, 1-5 bps each way is realistic
  (i.e. 2-10 bps round-trip).
* **Per-share commission.** Flat $/share; institutional rates ~$0.001-0.005.
* **Borrow cost.** Annualized rate charged daily on the short leg's
  notional. US large-caps that aren't hard-to-borrow run 25-75 bps annual.

The defaults are deliberately conservative — a strategy that profits at
these costs is one a real desk could fund.
"""

from __future__ import annotations

from dataclasses import dataclass

TRADING_DAYS_PER_YEAR = 252


@dataclass(frozen=True)
class CostModel:
    """All-in transaction-cost configuration.

    Parameters
    ----------
    half_spread_bps : float
        Bid-ask half-spread in basis points. Charged on every share on
        both legs, both entry and exit. Default 3.0 bps (= 6 bps round
        trip per leg).
    commission_per_share : float
        Flat $/share, charged on every fill. Default $0.003.
    borrow_bps_annual : float
        Annualized cost charged to the short leg's notional. Default 30 bps.
    min_commission_per_trade : float
        Floor commission per leg per trade. Default $1.00.
    """

    half_spread_bps: float = 3.0
    commission_per_share: float = 0.003
    borrow_bps_annual: float = 30.0
    min_commission_per_trade: float = 1.0

    def trade_cost(self, shares: float, price: float) -> float:
        """Cost of trading ``shares`` of an asset at ``price``.

        Sign-agnostic: ``shares`` may be positive (buy) or negative (sell);
        the cost is on the absolute notional.
        """
        notional = abs(shares) * price
        spread_cost = notional * (self.half_spread_bps / 1e4)
        commission = max(
            abs(shares) * self.commission_per_share,
            self.min_commission_per_trade,
        )
        return spread_cost + commission

    def daily_borrow_cost(self, short_notional: float) -> float:
        """Daily mark-to-market borrow charge on a short position.

        ``short_notional`` should already be positive (caller passes
        ``abs(short_position * price)``). Returns daily cost as a positive
        number — the backtester subtracts it from equity.
        """
        return short_notional * (self.borrow_bps_annual / 1e4) / TRADING_DAYS_PER_YEAR


# Zero-cost model — for testing the no-cost baseline so you can see how
# much of a strategy's apparent edge is destroyed by realistic costs.
ZERO_COSTS = CostModel(
    half_spread_bps=0.0,
    commission_per_share=0.0,
    borrow_bps_annual=0.0,
    min_commission_per_trade=0.0,
)
