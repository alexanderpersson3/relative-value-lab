"""Price data loader — yfinance fetch + on-disk CSV cache.

Two modes:

* **Online** (default): pulls adjusted close prices from yfinance, writes
  the result to ``cache_dir/{ticker}.csv`` for next time. Polite to use:
  yfinance throttles, so we sleep ~100ms between calls when batching.
* **Offline** (``offline=True``): refuses to touch the network; reads
  exclusively from ``cache_dir``. Use this in tests, in the bundled demo,
  and on any reproducibility-critical run.

The on-disk format is plain CSV with columns ``date,adj_close`` — small,
git-diff-friendly, human-inspectable. Storing as parquet would be faster
but invisible in PR review.

For the MVP universe (10 tickers × ~5 years daily), the total cache is
< 1 MB. Bundled in the repo so the demo backtest runs out-of-the-box.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import List, Optional

import pandas as pd

from .universe import Pair

logger = logging.getLogger(__name__)


YFINANCE_THROTTLE_S = 0.1


class DataError(RuntimeError):
    """Anything that goes wrong loading or caching price data."""


class PriceLoader:
    """Adjusted-close loader with deterministic on-disk cache.

    Parameters
    ----------
    cache_dir : Path
        Where ``{ticker}.csv`` files live. Created on first write if needed.
    offline : bool
        If True, never touch the network — read only from cache.
    """

    def __init__(self, cache_dir: Path, offline: bool = False):
        self.cache_dir = Path(cache_dir)
        self.offline = offline
        if not offline:
            # In online mode, ensure the directory exists for writes
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Cache layout
    # ------------------------------------------------------------------

    def _cache_path(self, ticker: str) -> Path:
        return self.cache_dir / f"{ticker}.csv"

    def _read_cache(self, ticker: str) -> pd.Series:
        path = self._cache_path(ticker)
        if not path.exists():
            raise DataError(f"No cached prices for {ticker!r} at {path}")
        df = pd.read_csv(path, parse_dates=["date"]).set_index("date")
        if "adj_close" not in df.columns:
            raise DataError(f"Cache file {path} missing 'adj_close' column")
        series = df["adj_close"].astype(float)
        series.name = ticker
        return series

    def _write_cache(self, ticker: str, series: pd.Series) -> None:
        path = self._cache_path(ticker)
        df = series.rename("adj_close").to_frame()
        df.index.name = "date"
        df.to_csv(path)
        logger.debug("Wrote %d rows for %s to %s", len(df), ticker, path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(
        self,
        ticker: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.Series:
        """Return the adjusted-close series for ``ticker``.

        ``start`` and ``end`` (YYYY-MM-DD, inclusive) clip the cached
        series; they are NOT used to decide whether to refetch — offline
        mode trusts the cache fully, and the cache is expected to be
        regenerated via :meth:`refresh` when fresh data is needed.
        """
        if self.offline:
            series = self._read_cache(ticker)
        else:
            try:
                series = self._read_cache(ticker)
            except DataError:
                self.refresh([ticker])
                series = self._read_cache(ticker)

        if start is not None:
            series = series[series.index >= pd.to_datetime(start)]
        if end is not None:
            series = series[series.index <= pd.to_datetime(end)]
        return series

    def load_pair(
        self,
        pair: Pair,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """Return a 2-column DataFrame [pair.leg_a, pair.leg_b] aligned by
        intersection of trading days. Rows with NaN on either side are dropped.
        """
        a = self.load(pair.leg_a, start=start, end=end)
        b = self.load(pair.leg_b, start=start, end=end)
        df = pd.concat([a, b], axis=1).dropna()
        if df.empty:
            raise DataError(
                f"No overlapping price observations for {pair.name} "
                f"in window [{start}, {end}]"
            )
        return df

    def refresh(self, tickers: List[str], start: str = "2020-01-01") -> None:
        """Pull fresh data from yfinance and overwrite the cache.

        Refuses to run in offline mode. Sleeps briefly between calls
        to stay under yfinance's rate limit.
        """
        if self.offline:
            raise DataError("refresh() called in offline mode — cannot fetch data")

        # Local import — yfinance has slow side effects on import
        import yfinance as yf  # noqa: WPS433

        for i, ticker in enumerate(tickers):
            if i > 0:
                time.sleep(YFINANCE_THROTTLE_S)
            logger.info("Fetching %s from yfinance (start=%s)", ticker, start)
            data = yf.download(
                ticker,
                start=start,
                progress=False,
                auto_adjust=False,
                threads=False,
            )
            if data.empty:
                raise DataError(f"yfinance returned no rows for {ticker!r}")
            # yfinance returns MultiIndex columns when threads=True; auto_adjust=False
            # keeps the Adj Close column we want.
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            if "Adj Close" not in data.columns:
                raise DataError(
                    f"yfinance response for {ticker!r} lacks 'Adj Close' "
                    f"(got {list(data.columns)})"
                )
            series = data["Adj Close"].dropna()
            series.name = ticker
            self._write_cache(ticker, series)
