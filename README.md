# Risk-Bounded Relative Value Lab

> Model-driven statistical arbitrage — pairs, PCA residuals, ETF-basket
> dislocations — with **named benchmarks and realistic costs**, not a curve-fit
> equity curve.

![License](https://img.shields.io/badge/code-MIT-green)
![Status](https://img.shields.io/badge/status-MVP--in--progress-blue)

## Why this matters

Relative-value books make money by isolating alpha and hedging out beta. Most
candidate "stat-arb" projects fail a quant interview because they're vectorised
Python with look-ahead bias and no cost model. This lab shows the opposite: a
disciplined path from cointegration theory to a portfolio with a beatable
baseline and honest transaction costs.

## Research basis

- **Gatev, Goetzmann & Rouwenhorst (2006), *Review of Financial Studies*** —
  the canonical pairs-trading study and its distance-based rule.
- **Avellaneda & Lee (2010), *Quantitative Finance*** — systematic stat-arb via
  PCA and ETF residuals across a large universe.
- **Engle & Granger (1987) / Johansen (1991)** — cointegration and the
  test machinery (ADF residuals, Johansen rank) that distinguish a real
  long-run relationship from spurious regression.
- **Master's theses to reverse-engineer (Nordic, surfaced — read & vet next):**
  - NHH (Norwegian School of Economics), *Statistical Arbitrage Trading with
    Implementation of…* — [openaccess.nhh.no](https://openaccess.nhh.no/nhh-xmlui/bitstream/handle/11250/2561266/masterthesis.PDF)
  - DiVA (Swedish academic repository), *Statistical Arbitrage* —
    [diva-portal.org](https://www.diva-portal.org/smash/get/diva2:1669549/FULLTEXT01.pdf)

  *(Workflow: ingest the PDF, isolate the math, map variables to live data, then
  re-implement and benchmark — this is the Doc 1 "reverse-engineer the thesis"
  differentiator, done for real instead of cited generically.)*

- **Frontier to push beyond (2025–2026):** *Statistical Arbitrage in Polish
  Equities via Deep Learning*
  ([arXiv 2512.02037](https://arxiv.org/abs/2512.02037)); *Language-Model-Guided RL
  in Quantitative Trading* ([arXiv 2508.02366](https://arxiv.org/abs/2508.02366)).
  Target: a deep / RL residual signal benchmarked against the classical
  cointegration rule.

**Hypothesis:** cointegrated instruments share a long-run equilibrium; the
stationary spread mean-reverts, and the edge survives only after costs and
careful avoidance of spurious pairs. (The drunk and the dog: both wander, but the
leash pulls the dog home.)

## Data

| Source | Provides | Cost | License caveat |
|---|---|---|---|
| Alpha Vantage | Historical equities/FX | Free tier | Key required |
| Polygon | Equities | Free "Basic" / cheap dev | Tiered |
| Kenneth French Data Library | Official factor series | Free | Open |
| SHoF (Swedish factors) | Nordic FF/Carhart | Restricted | Academic access |

## System design

```mermaid
flowchart LR
    A[Price universe] --> B[Pair / cluster selection]
    B --> C[ADF / Johansen cointegration tests]
    C --> D[Spread + hedge ratio]
    D --> E[Signals: z-score entry/exit]
    E --> F[Backtest w/ costs + benchmark]
```

## Results

*(MVP target)* Pairs / PCA-residual / ETF-basket strategies benchmarked against a
naive mean-reversion rule, reported net of slippage, transaction, and borrow
costs, with a clear "what happens when the spread breaks" failure analysis.

## Risks & limitations

Spurious cointegration · regime breaks · crowding · borrow availability · survivor
bias in the universe · costs eating the edge. All addressed explicitly.

## What I'd build next for a real firm

1. Barra-style risk model to neutralise momentum/size/value/sector exposure.
2. Live paper-trading harness sharing strategy code with the execution stack.
3. Capacity & turnover analysis under realistic ADV constraints.

## Reproducibility

```bash
pip install -r requirements.txt
python -m relative_value_lab.backtest --universe sp500 --strategy pca_residual
pytest
```

---

*Built to the standards in [`PORTFOLIO_POLICY.md`](../PORTFOLIO_POLICY.md).*
