"""Tests for the pair universe definitions."""

from __future__ import annotations

from relative_value_lab.universe import MVP_PAIRS, Pair, all_tickers


def test_mvp_universe_has_five_pairs():
    assert len(MVP_PAIRS) == 5


def test_all_pairs_have_thesis_and_sector():
    for p in MVP_PAIRS:
        assert p.thesis and len(p.thesis) > 20
        assert p.sector and " " in p.sector


def test_pair_name_format():
    p = Pair(leg_a="KO", leg_b="PEP", sector="x", thesis="y")
    assert p.name == "KO/PEP"


def test_all_tickers_returns_ten_unique_tickers():
    tickers = all_tickers()
    assert len(tickers) == 10
    assert len(set(tickers)) == 10


def test_all_tickers_includes_known_names():
    tickers = set(all_tickers())
    for known in ["KO", "PEP", "GS", "MS", "V", "MA", "XOM", "CVX", "JNJ", "PFE"]:
        assert known in tickers


def test_jnj_pfe_thesis_documents_known_regime_break():
    """The README sells the JNJ/PFE pair as 'a pair that should FAIL the
    cointegration test, demonstrating the screen works.' That story has
    to be discoverable from the universe definition."""
    pfe_pair = next(p for p in MVP_PAIRS if "PFE" in (p.leg_a, p.leg_b))
    thesis_lower = pfe_pair.thesis.lower()
    assert "covid" in thesis_lower or "regime break" in thesis_lower or "broke" in thesis_lower


def test_pair_is_frozen():
    """frozen=True so pairs can go into sets / dict keys safely."""
    import pytest
    p = Pair(leg_a="KO", leg_b="PEP", sector="x", thesis="y")
    with pytest.raises(Exception):
        p.leg_a = "WRONG"  # type: ignore
