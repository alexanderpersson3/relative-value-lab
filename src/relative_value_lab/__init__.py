"""relative-value-lab — risk-bounded statistical arbitrage.

Public API lives in the top-level submodules:

    universe       — fixed pair definitions
    data           — yfinance loader with CSV cache
    cointegration  — Engle-Granger test on pair residuals
    signals        — z-score signal generation        (next turn)
    backtest       — event-driven backtester          (next turn)
    costs          — spread + commission cost model   (next turn)
    metrics        — Sharpe, max DD, hit rate, etc.   (next turn)
    cli            — rvlab entry point                (next turn)

See README.md for scope and research basis.
"""

__version__ = "0.1.0"
