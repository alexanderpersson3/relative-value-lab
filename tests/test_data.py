"""Tests for the PriceLoader.

Hermetic: yfinance is monkeypatched so no network is touched. Real-data
integration tests live in tests/test_integration_pairs.py (slow marker).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from relative_value_lab.data import DataError, PriceLoader
from relative_value_lab.universe import Pair


def _write_cache(tmp_path: Path, ticker: str, values: list[tuple[str, float]]) -> None:
    df = pd.DataFrame(values, columns=["date", "adj_close"])
    df.to_csv(tmp_path / f"{ticker}.csv", index=False)


# ---------------------------------------------------------------------------
# Offline mode
# ---------------------------------------------------------------------------


def test_offline_load_reads_cached_csv(tmp_path):
    _write_cache(tmp_path, "KO", [("2024-01-02", 60.1), ("2024-01-03", 60.5), ("2024-01-04", 60.3)])
    loader = PriceLoader(cache_dir=tmp_path, offline=True)
    series = loader.load("KO")
    assert len(series) == 3
    assert series.iloc[0] == 60.1
    assert series.name == "KO"
    assert pd.api.types.is_datetime64_any_dtype(series.index)


def test_offline_load_raises_when_cache_missing(tmp_path):
    loader = PriceLoader(cache_dir=tmp_path, offline=True)
    with pytest.raises(DataError, match="No cached prices"):
        loader.load("NOPE")


def test_offline_load_clips_to_date_window(tmp_path):
    _write_cache(
        tmp_path, "KO",
        [("2024-01-02", 60.1), ("2024-02-15", 62.0), ("2024-06-01", 63.5), ("2024-09-30", 64.2)],
    )
    loader = PriceLoader(cache_dir=tmp_path, offline=True)
    series = loader.load("KO", start="2024-02-01", end="2024-06-30")
    assert len(series) == 2  # only Feb-15 and Jun-01 fall in the window


def test_load_pair_aligns_and_drops_misaligned_dates(tmp_path):
    _write_cache(
        tmp_path, "KO",
        [("2024-01-02", 60.0), ("2024-01-03", 60.5), ("2024-01-04", 60.3), ("2024-01-05", 60.1)],
    )
    _write_cache(
        tmp_path, "PEP",
        [("2024-01-02", 170.0), ("2024-01-04", 170.5), ("2024-01-05", 170.3)],
    )
    loader = PriceLoader(cache_dir=tmp_path, offline=True)
    pair = Pair(leg_a="KO", leg_b="PEP", sector="x", thesis="test")
    df = loader.load_pair(pair)
    # Only days present in BOTH should survive: 2024-01-02, 04, 05 (not 03)
    assert len(df) == 3
    assert "KO" in df.columns and "PEP" in df.columns


def test_load_pair_raises_when_no_overlap(tmp_path):
    _write_cache(tmp_path, "KO", [("2024-01-02", 60.0)])
    _write_cache(tmp_path, "PEP", [("2023-01-02", 170.0)])
    loader = PriceLoader(cache_dir=tmp_path, offline=True)
    pair = Pair(leg_a="KO", leg_b="PEP", sector="x", thesis="test")
    with pytest.raises(DataError, match="No overlapping"):
        loader.load_pair(pair, start="2024-01-01", end="2024-12-31")


def test_offline_loader_refuses_refresh(tmp_path):
    loader = PriceLoader(cache_dir=tmp_path, offline=True)
    with pytest.raises(DataError, match="offline mode"):
        loader.refresh(["KO"])


# ---------------------------------------------------------------------------
# Online mode (yfinance monkeypatched)
# ---------------------------------------------------------------------------


def test_refresh_writes_cache_from_yfinance(tmp_path, monkeypatch):
    """When yfinance returns data, the loader caches it and subsequent reads
    work offline-style."""
    fake_df = pd.DataFrame(
        {
            "Open": [60.0, 60.5, 60.3],
            "High": [60.2, 60.7, 60.4],
            "Low": [59.8, 60.2, 60.1],
            "Close": [60.1, 60.5, 60.3],
            "Adj Close": [60.1, 60.5, 60.3],
            "Volume": [1_000_000, 1_100_000, 950_000],
        },
        index=pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"], name="Date"),
    )

    # Patch yfinance.download
    import yfinance as yf
    monkeypatch.setattr(yf, "download", lambda *args, **kwargs: fake_df.copy())

    loader = PriceLoader(cache_dir=tmp_path, offline=False)
    loader.refresh(["KO"])

    cached = tmp_path / "KO.csv"
    assert cached.exists()
    df = pd.read_csv(cached)
    assert list(df.columns) == ["date", "adj_close"]
    assert len(df) == 3
    assert df["adj_close"].iloc[0] == 60.1


def test_online_load_auto_refreshes_when_cache_missing(tmp_path, monkeypatch):
    fake_df = pd.DataFrame(
        {"Adj Close": [60.1, 60.5]},
        index=pd.DatetimeIndex(["2024-01-02", "2024-01-03"], name="Date"),
    )
    import yfinance as yf
    monkeypatch.setattr(yf, "download", lambda *args, **kwargs: fake_df.copy())

    loader = PriceLoader(cache_dir=tmp_path, offline=False)
    # Cache is empty; load should trigger refresh
    series = loader.load("KO")
    assert len(series) == 2
    assert (tmp_path / "KO.csv").exists()


def test_refresh_raises_when_yfinance_returns_empty(tmp_path, monkeypatch):
    import yfinance as yf
    monkeypatch.setattr(yf, "download", lambda *args, **kwargs: pd.DataFrame())
    loader = PriceLoader(cache_dir=tmp_path, offline=False)
    with pytest.raises(DataError, match="no rows"):
        loader.refresh(["NOPE"])


def test_refresh_raises_when_adj_close_missing(tmp_path, monkeypatch):
    """A yfinance schema change that drops Adj Close should fail loudly."""
    fake_df = pd.DataFrame(
        {"Close": [60.1]},
        index=pd.DatetimeIndex(["2024-01-02"], name="Date"),
    )
    import yfinance as yf
    monkeypatch.setattr(yf, "download", lambda *args, **kwargs: fake_df.copy())
    loader = PriceLoader(cache_dir=tmp_path, offline=False)
    with pytest.raises(DataError, match="Adj Close"):
        loader.refresh(["KO"])
