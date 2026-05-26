"""Integration tests against the bundled real-data CSV cache.

These tests run the full data + cointegration pipeline against the actual
yfinance-sourced prices committed to ``data/sample/``. They're not slow
(they read CSVs from disk and run ADF in <2s) but they're tagged ``slow``
so they don't fire on every save while iterating on the strategy layer.

Run via ``pytest -m slow`` — these are the tests the README's Results
table references.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from relative_value_lab.cointegration import engle_granger_test
from relative_value_lab.data import PriceLoader
from relative_value_lab.universe import MVP_PAIRS

REPO_ROOT = Path(__file__).parent.parent
CACHE = REPO_ROOT / "data" / "sample"


pytestmark = pytest.mark.slow


def _offline_loader() -> PriceLoader:
    return PriceLoader(cache_dir=CACHE, offline=True)


def test_all_universe_tickers_cached():
    """The bundled cache must contain every ticker the universe references —
    a broken bundle makes the demo unrunnable."""
    expected = {p.leg_a for p in MVP_PAIRS} | {p.leg_b for p in MVP_PAIRS}
    cached = {p.stem for p in CACHE.glob("*.csv")}
    missing = expected - cached
    assert not missing, f"Missing cache files for: {missing}"


def test_cached_series_have_full_window():
    loader = _offline_loader()
    for ticker in {p.leg_a for p in MVP_PAIRS} | {p.leg_b for p in MVP_PAIRS}:
        s = loader.load(ticker)
        # 5y daily history should be ~1250 trading days; allow some slack
        assert len(s) > 1000, f"{ticker} cache truncated: {len(s)} rows"
        # Should reach into recent past
        assert s.index.max().year >= 2024, f"{ticker} cache ends {s.index.max()}"


def test_strongly_cointegrated_pair_v_ma_passes():
    """V/MA — payment networks — should be deeply cointegrated. Pin so a
    future yfinance schema change doesn't silently break the screen."""
    loader = _offline_loader()
    pair = next(p for p in MVP_PAIRS if p.name == "V/MA")
    df = loader.load_pair(pair, start="2021-01-01", end="2024-12-31")
    res = engle_granger_test(np.log(df["V"]), np.log(df["MA"]), leg_a_name="V", leg_b_name="MA")
    assert res.is_cointegrated, f"V/MA expected cointegrated, got p={res.adf_pvalue:.4f}"
    assert res.adf_pvalue < 0.01  # strong rejection


def test_gs_ms_banks_pair_passes():
    loader = _offline_loader()
    pair = next(p for p in MVP_PAIRS if p.name == "GS/MS")
    df = loader.load_pair(pair, start="2021-01-01", end="2024-12-31")
    res = engle_granger_test(np.log(df["GS"]), np.log(df["MS"]), leg_a_name="GS", leg_b_name="MS")
    assert res.is_cointegrated


def test_ko_pep_pair_fails_post_2020_as_documented():
    """KO/PEP should NOT cointegrate over 2021-2024 — both beverage majors
    diverged in post-COVID pricing dynamics. This is part of the demo
    narrative: 'pairs that intuition says should work, but the screen
    correctly rejects'. Pin so we notice if a yfinance refresh changes it."""
    loader = _offline_loader()
    pair = next(p for p in MVP_PAIRS if p.name == "KO/PEP")
    df = loader.load_pair(pair, start="2021-01-01", end="2024-12-31")
    res = engle_granger_test(np.log(df["KO"]), np.log(df["PEP"]), leg_a_name="KO", leg_b_name="PEP")
    assert not res.is_cointegrated, (
        f"KO/PEP unexpectedly cointegrated (p={res.adf_pvalue:.4f}); "
        f"investigate whether the underlying data changed"
    )
    assert res.adf_pvalue > 0.10


def test_jnj_pfe_hedge_ratio_signals_regime_break():
    """JNJ/PFE may pass ADF but with a hedge ratio so far from 1.0 that it
    signals a broken relationship. The README mentions this as the
    'demonstrate-the-screen's-limit' pair: low p-value alone is not
    sufficient evidence of a tradable relationship."""
    loader = _offline_loader()
    pair = next(p for p in MVP_PAIRS if p.name == "JNJ/PFE")
    df = loader.load_pair(pair, start="2021-01-01", end="2024-12-31")
    res = engle_granger_test(np.log(df["JNJ"]), np.log(df["PFE"]),
                              leg_a_name="JNJ", leg_b_name="PFE")
    # The hedge ratio is well outside the (0.5, 2.0) range a healthy pair
    # would show — a sanity check the production v2 should formalize.
    assert res.hedge_ratio < 0.5 or res.hedge_ratio > 2.0, (
        f"JNJ/PFE hedge ratio is {res.hedge_ratio:.3f} — expected pathological"
    )
