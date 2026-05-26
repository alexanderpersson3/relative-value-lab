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


# ---------------------------------------------------------------------------
# Extended candidate universe — for multiple-testing-corrected screening
# ---------------------------------------------------------------------------

# 10 additional candidate pairs across sectors. Combined with MVP_PAIRS this
# gives 15 candidate pairs over 30 unique tickers — enough universe size for
# Bonferroni / Benjamini-Hochberg corrections to make a meaningful difference
# (at 15 tests, naive p<0.05 has expected 0.75 false positives under the null).
EXTENDED_PAIRS: list[Pair] = [
    Pair(leg_a="F", leg_b="GM", sector="Consumer Discretionary / Autos",
         thesis="US auto majors; common driver is consumer demand + commodity input costs."),
    Pair(leg_a="HD", leg_b="LOW", sector="Consumer Discretionary / Home Improvement",
         thesis="Duopolistic big-box home improvement; housing-cycle co-movers."),
    Pair(leg_a="WMT", leg_b="TGT", sector="Consumer Staples / Mass Retail",
         thesis="Mass-market retailers with overlapping customer base and store-footprint exposure."),
    Pair(leg_a="LMT", leg_b="RTX", sector="Industrials / Defense Primes",
         thesis="US prime defense contractors; common driver is DoD budget cycle."),
    Pair(leg_a="BAC", leg_b="C", sector="Financials / Money-Center Banks",
         thesis="Large diversified US money-center banks; rate-sensitivity and credit-cycle co-movers."),
    Pair(leg_a="T", leg_b="VZ", sector="Communications / Telecom",
         thesis="US telecom incumbents; similar capex profile, regulated price dynamics."),
    Pair(leg_a="UPS", leg_b="FDX", sector="Industrials / Logistics",
         thesis="Parcel-logistics duopoly; common driver is e-commerce volume + fuel costs."),
    Pair(leg_a="KMB", leg_b="CL", sector="Consumer Staples / Household Products",
         thesis="Personal-care and tissue/household majors; co-moving on commodity and FX."),
    Pair(leg_a="DUK", leg_b="SO", sector="Utilities / Regulated Electrics",
         thesis="Regulated US Southeast electric utilities; rate-base growth + rate-setting environment."),
    Pair(leg_a="MMM", leg_b="GE", sector="Industrials / Multi-Industry",
         thesis="Diversified industrials with similar end-market exposure (aerospace, infrastructure, healthcare)."),
]


ALL_PAIRS: list[Pair] = MVP_PAIRS + EXTENDED_PAIRS


def all_extended_tickers() -> list[str]:
    """Unique tickers across MVP_PAIRS + EXTENDED_PAIRS — for batch fetching
    when doing a multiple-testing-corrected universe sweep."""
    seen: list[str] = []
    for p in ALL_PAIRS:
        for t in (p.leg_a, p.leg_b):
            if t not in seen:
                seen.append(t)
    return seen
