"""Pair definitions for the MVP universe.

The five pairs are classic cross-sector cointegration candidates: each pair
has two large-cap US-listed names in the same sub-industry, where economic
substitutability gives a plausible long-run equilibrium relationship.

Including PFE/JNJ deliberately: their cointegration has historically broken
down (PFE's COVID-era revenue distortion + post-2023 reversion). That
failure mode is part of the demo — a cointegration screen that flags it as
non-cointegrated *after* the break is the screen working.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Pair:
    """One candidate cointegrated pair.

    ``leg_a`` and ``leg_b`` are tickers; the cointegration regression
    ``leg_a = α + β · leg_b`` defines the spread. Direction matters for
    interpretation but is symmetric in the test (we re-fit both ways and
    take the lower ADF p-value).
    """

    leg_a: str
    leg_b: str
    sector: str
    thesis: str

    @property
    def name(self) -> str:
        return f"{self.leg_a}/{self.leg_b}"


# Fixed MVP universe. Tickers are NYSE/NASDAQ — yfinance resolves them
# without prefix. Sector tags are coarse; not used for trading logic.
MVP_PAIRS: list[Pair] = [
    Pair(
        leg_a="KO",
        leg_b="PEP",
        sector="Consumer Staples / Beverages",
        thesis="Both dominant beverage majors with similar global footprint; revenue cycles broadly co-move; substitutability in shelf-space.",
    ),
    Pair(
        leg_a="GS",
        leg_b="MS",
        sector="Financials / Bulge-Bracket Banks",
        thesis="Both US-domiciled bulge-bracket investment banks; share macro rate sensitivity and capital-markets cyclicality.",
    ),
    Pair(
        leg_a="V",
        leg_b="MA",
        sector="Financials / Payment Networks",
        thesis="Both operate near-identical card-network business models; tightly coupled to global consumer transaction volume.",
    ),
    Pair(
        leg_a="XOM",
        leg_b="CVX",
        sector="Energy / Integrated Oil",
        thesis="Both US integrated supermajors with similar upstream/downstream mix; common driver is crude price level.",
    ),
    Pair(
        leg_a="JNJ",
        leg_b="PFE",
        sector="Healthcare / Large-Cap Pharma",
        thesis="Both diversified large-cap pharma. *(Historical caveat: PFE's COVID-era revenue distortion broke the relationship 2021-2023; expect ADF to fail or flag the regime break.)*",
    ),
]


def all_tickers() -> list[str]:
    """Flat unique ticker list across the MVP universe — for batch fetching."""
    seen: list[str] = []
    for p in MVP_PAIRS:
        for t in (p.leg_a, p.leg_b):
            if t not in seen:
                seen.append(t)
    return seen
