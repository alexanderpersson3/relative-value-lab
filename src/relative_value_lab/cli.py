"""Command-line entry point for relative-value-lab.

Usage::

    rvlab screen                          # cointegration on all MVP pairs
    rvlab backtest --pair V/MA            # run a backtest, print stats
    rvlab backtest --pair V/MA --plot     # also save equity-curve PNG
    rvlab refresh                         # refetch yfinance cache

The pair argument is one of the names from ``universe.MVP_PAIRS``
(KO/PEP, GS/MS, V/MA, XOM/CVX, JNJ/PFE).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

import click
import numpy as np

from . import __version__
from .backtest import event_driven_backtest
from .cointegration import engle_granger_test
from .costs import ZERO_COSTS, CostModel
from .data import PriceLoader
from .metrics import compute_stats, format_stats_table
from .screening import format_summary_table, screen_universe
from .signals import compute_rolling_zscore, compute_spread, generate_signals
from .universe import ALL_PAIRS, MVP_PAIRS, all_tickers


DEFAULT_CACHE = "data/sample"
DEFAULT_FORMATION = ("2021-01-01", "2021-12-31")
DEFAULT_TRADING = ("2022-01-01", "2024-12-31")


def _find_pair(name: str):
    for p in MVP_PAIRS:
        if p.name == name:
            return p
    raise click.UsageError(
        f"Unknown pair {name!r}. Available: {', '.join(p.name for p in MVP_PAIRS)}"
    )


@click.group()
@click.version_option(__version__, prog_name="rvlab")
def main():
    """Risk-bounded statistical arbitrage lab."""


@main.command()
@click.option("--start", default="2021-01-01", show_default=True)
@click.option("--end", default="2024-12-31", show_default=True)
@click.option("--cache-dir", default=DEFAULT_CACHE, show_default=True,
              type=click.Path(file_okay=False))
def screen(start: str, end: str, cache_dir: str):
    """Run cointegration screen on all MVP pairs over [start, end]."""
    loader = PriceLoader(cache_dir=Path(cache_dir), offline=True)
    click.echo(f"{'Pair':<10}  {'n':>5}  {'β':>8}  {'ADF stat':>10}  {'p-value':>8}  cointegrated?")
    click.echo("-" * 70)
    for pair in MVP_PAIRS:
        try:
            df = loader.load_pair(pair, start=start, end=end)
        except Exception as e:
            click.echo(f"{pair.name:<10}  ERROR: {e}")
            continue
        log_a = np.log(df[pair.leg_a])
        log_b = np.log(df[pair.leg_b])
        r = engle_granger_test(log_a, log_b, leg_a_name=pair.leg_a, leg_b_name=pair.leg_b)
        flag = "✓" if r.is_cointegrated else "✗"
        click.echo(
            f"{pair.name:<10}  {r.n_obs:>5}  {r.hedge_ratio:>8.4f}  "
            f"{r.adf_statistic:>10.3f}  {r.adf_pvalue:>8.4f}  {flag}"
        )


@main.command(name="screen-extended")
@click.option("--start", default="2021-01-01", show_default=True)
@click.option("--end", default="2024-12-31", show_default=True)
@click.option("--alpha", default=0.05, show_default=True,
              help="Per-test α (also used as BH-FDR q)")
@click.option("--cache-dir", default=DEFAULT_CACHE, show_default=True,
              type=click.Path(file_okay=False))
def screen_extended(start: str, end: str, alpha: float, cache_dir: str):
    """Multiple-testing-corrected screen across the EXTENDED universe (15 pairs).

    Runs Engle-Granger on every pair, reports Bonferroni (FWER) and
    Benjamini-Hochberg (FDR) corrected verdicts alongside the naive
    per-pair p-value. The point: out of 15 pair tests at α=0.05, expected
    false positives under the null is 0.75 — without correction you're
    cherry-picking.
    """
    loader = PriceLoader(cache_dir=Path(cache_dir), offline=True)
    results = screen_universe(ALL_PAIRS, loader, start=start, end=end, alpha=alpha)
    click.echo(format_summary_table(results, alpha=alpha))


@main.command()
@click.option("--pair", required=True, help="One of the pair names; see 'rvlab screen'")
@click.option("--formation-start", default=DEFAULT_FORMATION[0], show_default=True)
@click.option("--formation-end", default=DEFAULT_FORMATION[1], show_default=True)
@click.option("--trading-start", default=DEFAULT_TRADING[0], show_default=True)
@click.option("--trading-end", default=DEFAULT_TRADING[1], show_default=True)
@click.option("--lookback", default=60, show_default=True, help="Rolling z-score lookback (days)")
@click.option("--entry-z", default=2.0, show_default=True)
@click.option("--exit-z", default=0.5, show_default=True)
@click.option("--stop-z", default=3.5, show_default=True)
@click.option("--leg-notional", default=100_000.0, show_default=True)
@click.option("--initial-capital", default=1_000_000.0, show_default=True)
@click.option("--cache-dir", default=DEFAULT_CACHE, show_default=True,
              type=click.Path(file_okay=False))
@click.option("--output", "-o", default=None,
              type=click.Path(dir_okay=False), help="Write equity CSV to this path")
@click.option("--plot", is_flag=True, help="Save matplotlib equity-curve PNG next to --output")
def backtest(pair, formation_start, formation_end, trading_start, trading_end,
             lookback, entry_z, exit_z, stop_z, leg_notional, initial_capital,
             cache_dir, output, plot):
    """Backtest a single pair: cointegration on formation window, trade out-of-sample."""
    pair_obj = _find_pair(pair)
    loader = PriceLoader(cache_dir=Path(cache_dir), offline=True)

    formation = loader.load_pair(pair_obj, start=formation_start, end=formation_end)
    trading = loader.load_pair(pair_obj, start=trading_start, end=trading_end)

    # Cointegration on the formation window only (no look-ahead into trading)
    log_a_f = np.log(formation[pair_obj.leg_a])
    log_b_f = np.log(formation[pair_obj.leg_b])
    coint = engle_granger_test(
        log_a_f, log_b_f,
        leg_a_name=pair_obj.leg_a, leg_b_name=pair_obj.leg_b,
        bidirectional=False,  # honest: fix the direction at formation time
    )
    click.echo(f"\n== {pair_obj.name} ==")
    click.echo(f"Formation window {formation_start}..{formation_end}: "
               f"β={coint.hedge_ratio:.4f}  ADF p={coint.adf_pvalue:.4f}  "
               f"{'cointegrated' if coint.is_cointegrated else 'NOT cointegrated'}")
    if not coint.is_cointegrated:
        click.echo("WARNING: formation-window screen rejected — backtest proceeds for diagnostic purposes only.")

    # Signals computed on the trading-window spread using the formation β
    spread = compute_spread(trading, hedge_ratio=coint.hedge_ratio,
                            leg_a=pair_obj.leg_a, leg_b=pair_obj.leg_b)
    z = compute_rolling_zscore(spread, lookback=lookback)
    sig = generate_signals(z, entry_z=entry_z, exit_z=exit_z, stop_z=stop_z)

    # Run twice: with realistic costs, and with zero costs for cost-drag attribution
    with_costs = event_driven_backtest(
        trading, sig, hedge_ratio=coint.hedge_ratio,
        leg_a=pair_obj.leg_a, leg_b=pair_obj.leg_b,
        initial_capital=initial_capital, leg_notional=leg_notional,
        cost_model=CostModel(),
    )
    zero_cost = event_driven_backtest(
        trading, sig, hedge_ratio=coint.hedge_ratio,
        leg_a=pair_obj.leg_a, leg_b=pair_obj.leg_b,
        initial_capital=initial_capital, leg_notional=leg_notional,
        cost_model=ZERO_COSTS,
    )

    stats_costed = compute_stats(with_costs)
    stats_zero = compute_stats(zero_cost)

    click.echo()
    click.echo(format_stats_table(stats_costed, label="With realistic costs"))
    click.echo()
    click.echo(format_stats_table(stats_zero, label="Zero-cost baseline"))
    click.echo()
    cost_drag_pct = (stats_zero.total_return - stats_costed.total_return) * 100
    click.echo(f"Cost drag: {cost_drag_pct:.3f} pp of total return")
    click.echo(f"({'%.1f' % (cost_drag_pct / (stats_zero.total_return * 100) * 100)}% of gross returns lost to costs)"
               if stats_zero.total_return > 0 else "")

    if output:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        equity_df = with_costs.equity.to_frame("equity_with_costs").join(
            zero_cost.equity.to_frame("equity_zero_cost")
        ).join(
            with_costs.cumulative_cost.to_frame("cumulative_cost")
        ).join(
            with_costs.position.to_frame("position")
        )
        equity_df.to_csv(out_path)
        click.echo(f"Wrote equity time series to {out_path}", err=True)

        if plot:
            png_path = out_path.with_suffix(".png")
            _plot_equity_curve(equity_df, pair_obj.name, png_path)
            click.echo(f"Wrote equity-curve plot to {png_path}", err=True)


def _plot_equity_curve(equity_df, pair_name: str, output_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})

    ax1.plot(equity_df.index, equity_df["equity_zero_cost"], color="#999", linewidth=1.0,
             label="Zero-cost baseline", linestyle="--")
    ax1.plot(equity_df.index, equity_df["equity_with_costs"], color="#1f77b4", linewidth=1.5,
             label="With realistic costs")
    ax1.axhline(y=equity_df["equity_with_costs"].iloc[0], color="#aaa", linewidth=0.5)
    ax1.set_title(f"{pair_name} — out-of-sample equity curve", fontsize=13)
    ax1.set_ylabel("Equity ($)")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.3)

    ax2.fill_between(equity_df.index, 0, equity_df["position"], step="post",
                     color="#1f77b4", alpha=0.4)
    ax2.set_ylim(-1.2, 1.2)
    ax2.set_yticks([-1, 0, 1])
    ax2.set_yticklabels(["short spread", "flat", "long spread"])
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


@main.command()
@click.option("--cache-dir", default=DEFAULT_CACHE, show_default=True,
              type=click.Path(file_okay=False))
@click.option("--start", default="2020-01-01", show_default=True)
def refresh(cache_dir: str, start: str):
    """Refetch all universe tickers from yfinance (online, requires internet)."""
    loader = PriceLoader(cache_dir=Path(cache_dir), offline=False)
    tickers = all_tickers()
    click.echo(f"Refreshing {len(tickers)} tickers from yfinance, start={start}...")
    loader.refresh(tickers, start=start)
    files = list(Path(cache_dir).glob("*.csv"))
    total = sum(p.stat().st_size for p in files)
    click.echo(f"Done. {len(files)} files, {total/1024:.1f} KB total.")


if __name__ == "__main__":
    main()
