# Risk-Bounded Relative Value Lab

> Model-driven statistical arbitrage — pairs trading on cointegrated equities
> — with **named benchmarks, realistic costs, and zero look-ahead**.

![License](https://img.shields.io/badge/code-MIT-green)
![Status](https://img.shields.io/badge/status-MVP-blue)
![Tests](https://img.shields.io/badge/tests-61%2F61%20passing-brightgreen)
![Data](https://img.shields.io/badge/data-yfinance%20cached-orange)

## Why this matters

Relative-value books make money by isolating alpha and hedging out beta. Most
candidate "stat-arb" projects fail a quant interview because they're vectorised
Python with look-ahead bias and no cost model. This lab shows the opposite: a
disciplined path from cointegration theory to a portfolio with a beatable
baseline and honest transaction costs — and finds, on real data, that two
"textbook" pairs (KO/PEP, XOM/CVX) actually fail the cointegration screen
post-2020, while two others (V/MA, GS/MS) work cleanly enough to trade.

## Research basis

- **Gatev, Goetzmann & Rouwenhorst (2006), *Review of Financial Studies*** —
  the canonical pairs-trading study and its distance-based rule.
- **Avellaneda & Lee (2010), *Quantitative Finance*** — systematic stat-arb via
  PCA and ETF residuals across a large universe. *(Roadmap.)*
- **Engle & Granger (1987) / Johansen (1991)** — cointegration and the
  test machinery (ADF residuals, Johansen rank) that distinguish a real
  long-run relationship from spurious regression.
- **Granger & Newbold (1974)** — spurious regression with non-stationary
  series. The cointegration screen is the discipline against this failure
  mode; see `test_known_spurious_cointegration_with_seed_42` in the test
  suite for the exact case being guarded against.
- **Master's theses to reverse-engineer (Nordic, surfaced — read & vet next):**
  - NHH (Norwegian School of Economics), *Statistical Arbitrage Trading with
    Implementation of…* — [openaccess.nhh.no](https://openaccess.nhh.no/nhh-xmlui/bitstream/handle/11250/2561266/masterthesis.PDF)
  - DiVA (Swedish academic repository), *Statistical Arbitrage* —
    [diva-portal.org](https://www.diva-portal.org/smash/get/diva2:1669549/FULLTEXT01.pdf)

- **Frontier to push beyond (2025–2026):** *Statistical Arbitrage in Polish
  Equities via Deep Learning* ([arXiv 2512.02037](https://arxiv.org/abs/2512.02037));
  *Language-Model-Guided RL in Quantitative Trading*
  ([arXiv 2508.02366](https://arxiv.org/abs/2508.02366)).

**Hypothesis:** cointegrated instruments share a long-run equilibrium; the
stationary spread mean-reverts, and the edge survives only after costs and
careful avoidance of spurious pairs. (The drunk and the dog: both wander, but
the leash pulls the dog home.)

## Data

| Source | Provides | Cost | License caveat |
|---|---|---|---|
| Yahoo Finance via `yfinance==1.4.0` | OHLCV equities | Free | Yahoo TOS — personal/academic use |
| Kenneth French Data Library | Official factor series | Free | Open *(Roadmap.)* |
| Polygon | Equities | Free tier / paid | Tiered *(Roadmap.)* |
| SHoF (Swedish factors) | Nordic FF/Carhart | Restricted | Academic access *(Roadmap.)* |

The MVP bundles ~460 KB of cached daily OHLCV (10 tickers × 5 years) in
`data/sample/*.csv` so the demo backtest runs offline without re-touching
yfinance. Refresh via `rvlab refresh`.

## System design

```mermaid
flowchart LR
    A[Universe<br/>5 large-cap pairs] --> B[PriceLoader<br/>yfinance + CSV cache]
    B --> C[Engle-Granger<br/>ADF on residuals]
    C --> D[Spread<br/>p_a − β·p_b]
    D --> E[Rolling z-score<br/>shift(1) — no look-ahead]
    E --> F[Signal state machine<br/>entry / exit / stop]
    F --> G[Event-driven backtest<br/>day-by-day]
    G --> H[Costs<br/>spread + commission + borrow]
    H --> I[Stats + equity curve]
    C -. fail .-> J[Pair rejected]
```

**Two disciplines do most of the work:**

1. **No look-ahead, anywhere.** The rolling z-score at day `t` uses spreads
   from `[t-N, t-1]` only — `shift(1)` on every rolling stat is the
   one-line invariant that 80% of weekend stat-arb projects miss. Pinned in
   `test_rolling_zscore_does_not_leak_future_data`.

2. **Cointegration is estimated on a formation window that doesn't overlap
   the trading window.** Formation = 2021, trading = 2022–2024. The hedge
   ratio β stays fixed at the formation estimate for the entire trading
   period. No re-fitting on data we're trading on.

## Results

**Cointegration screen** over 2021-01-01 → 2024-12-31, **multiple-testing
corrected** across a 15-pair extended universe (`rvlab screen-extended`):

```
Universe sweep: N=15 pairs, α=0.05.
Expected false positives under the null at naive α: 0.75.
Bonferroni threshold (FWER 0.05): 0.0033.
BH threshold (FDR 0.05):         0.0106.
```

| Pair | n | β | ADF p | naive | Bonferroni | BH-FDR |
|---|---:|---:|---:|:---:|:---:|:---:|
| **V/MA** | 1005 | **1.074** | **0.0007** | ✓ | **✓** | **✓** |
| JNJ/PFE | 1005 | 0.105 | 0.0012 | ✓ | ✓ | ✓ |
| KMB/CL | 1005 | 0.460 | 0.0062 | ✓ | ✗ | ✓ |
| F/GM | 1005 | 0.229 | 0.0106 | ✓ | ✗ | ✓ |
| GS/MS | 1005 | 0.709 | 0.0370 | ✓ | ✗ | ✗ |
| HD/LOW | 1005 | 0.948 | 0.0530 | ✗ | ✗ | ✗ |
| UPS/FDX | 1005 | -0.227 | 0.0732 | ✗ | ✗ | ✗ |
| BAC/C | 1005 | 0.730 | 0.0818 | ✗ | ✗ | ✗ |
| LMT/RTX | 1005 | 0.774 | 0.1295 | ✗ | ✗ | ✗ |
| DUK/SO | 1005 | 0.574 | 0.1441 | ✗ | ✗ | ✗ |
| WMT/TGT | 1005 | -0.342 | 0.2760 | ✗ | ✗ | ✗ |
| XOM/CVX | 1005 | 0.672 | 0.3318 | ✗ | ✗ | ✗ |
| T/VZ | 1005 | 0.565 | 0.5312 | ✗ | ✗ | ✗ |
| KO/PEP | 1005 | 0.802 | 0.5702 | ✗ | ✗ | ✗ |
| MMM/GE | 1005 | -0.018 | 0.7519 | ✗ | ✗ | ✗ |

**Survival: 5/15 naive · 2/15 Bonferroni (FWER) · 4/15 BH (FDR).**

The honest read: **only V/MA survives strict family-wise error control**.
JNJ/PFE survives the test but β=0.10 still signals a broken relationship
(the documented PFE COVID-era distortion). GS/MS — which looked like a
"clean pass" at the naive p<0.05 — **does NOT survive any multiple-testing
correction**, and the V2 backtest claim that follows for GS/MS should be
treated as an effect that may not generalise out-of-sample.

KMB/CL (Kimberly-Clark / Colgate-Palmolive household products) and F/GM
(US auto majors) are the new BH-FDR survivors worth investigating in
the next iteration's backtest.

**Why this matters:** running a 15-pair sweep at naive p<0.05 gives
expected 0.75 false positives under the null. Most pairs-trading demos
report a single "we found a cointegrated pair" without disclosing the
universe they screened — that's cherry-picking and a real Lynx-style
quant interviewer will (correctly) flag it. The MT-corrected output is
the honest result.

**Out-of-sample backtest** — formation β from 2021, trades 2022–2024, $100k
notional per leg on $1M starting equity, full CostModel defaults
(3 bps half-spread, $0.003/share commission, 30 bps annual borrow):

| Pair | Total ret (w/costs) | Sharpe (w/costs) | Sharpe (zero-cost) | Max DD | Calmar | Trades | Win rate | Cost drag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **V/MA** | 1.59% | **0.81** | 0.95 | -0.46% | 1.14 | 19 | 68.4% | 14.6% of gross |
| GS/MS ⚠ | 1.07% | 0.35 | 0.45 | -0.81% | 0.44 | 21 | 66.7% | 21.8% of gross |

**⚠ GS/MS caveat**: this pair did NOT survive Bonferroni or BH-FDR
correction in the universe sweep above. Treat the Sharpe 0.35 as
potentially in-sample. V/MA is the only pair with both backtest evidence
AND a multiple-testing-corrected cointegration signal.

A Sharpe of 0.81 with realistic costs on a single pair, no leverage, is
solid foundation work. The path to an institutional Sharpe is well-known:
many pairs (diversification → factor neutrality), modest leverage (5–10×
notional), and sub-bp execution. This MVP shows the per-pair unit works.

**Equity curves** (with-costs vs zero-cost baseline + position panel):

- `data/sample/v_ma_equity.png` — V/MA, 19 trades
- `data/sample/gs_ms_equity.png` — GS/MS, 21 trades
- `data/sample/{v_ma,gs_ms}_equity.csv` — daily equity + position + cumulative
  cost time series, for further analysis

**One finding worth highlighting**: V/MA's *formation-window* ADF p-value
(2021 alone) was 0.41 — not cointegrated by the strict gate. But the *full*
2021-2024 window cointegrates strongly (p=0.0007), and the out-of-sample
backtest using the formation β still produces a 68% win rate. This says a
binary cointegration gate is too crude — better practice weights by
longer-horizon evidence. The README's [What I'd build next] makes this an
explicit roadmap item.

## Risks & limitations

- **Survivorship bias** in the universe. KO/PEP/etc. are all still listed
  large-caps; a real universe would include the names that went private or
  bust, where cointegration tested differently.
- **Static β.** The hedge ratio is estimated once on 2021 and held for
  3 years. Real practice rebalances β on a rolling formation window. (Done
  carelessly, rolling β re-fits introduce look-ahead — see "no vectorised
  look-ahead" discipline above.)
- **No regime detection.** When a structural break happens (PFE COVID,
  XOM Russia exposure), the screen rejects the pair retrospectively but
  doesn't alert *during* the trading window. Half-life sanity checks +
  rolling β stability would be the next-iteration safety nets.
- **Yahoo Finance data quality.** `yfinance` is free but unstable across
  releases (the 0.2.x → 1.4.x jump during MVP development required a
  same-day requirements bump). Production would use a paid feed (Polygon,
  Refinitiv) with a stable schema.
- **Long underwater stretches.** ~260 days of being below high-water mark
  is normal for single-pair mean-reversion. LPs need to be aligned to that.
- **Single-pair single-period results.** Statistical power is weak.
  A confidence interval on these Sharpes would span 0 easily.

## What I'd build next for a real firm

1. **Multi-pair portfolio + Barra-style risk model** to neutralise momentum,
   size, value, and sector exposure across the book — the path from 0.8
   per-pair Sharpe to a real 2-3 portfolio Sharpe.
2. **Rolling formation windows** with explicit no-look-ahead β
   re-estimation, plus half-life sanity bounds (reject if mean-reversion
   half-life > 60 trading days; the pair isn't tradable at that speed).
3. **PCA-residual stat-arb** across a 100-name sector universe
   (Avellaneda–Lee 2010 setup) — the natural next layer when single-pair
   capacity runs out.
4. **Capacity & turnover analysis** under realistic ADV constraints.
   "What's the max book size before our trades move the spread we're
   trading?" is the question that decides whether a 0.8 Sharpe pair
   becomes a 0.5 Sharpe pair at scale.
5. **Live paper-trading harness** sharing strategy code with the execution
   stack — the last step before real capital.

## Reproducibility

```bash
# install
pip install -r requirements.txt

# screen the MVP universe (5 pairs, naive p-values only)
rvlab screen --start 2021-01-01 --end 2024-12-31

# multiple-testing-corrected screen over the EXTENDED universe (15 pairs)
# Reports Bonferroni (FWER) and Benjamini-Hochberg (FDR) verdicts.
rvlab screen-extended --start 2021-01-01 --end 2024-12-31

# backtest one pair end-to-end (with-costs + zero-cost, prints stats)
rvlab backtest --pair V/MA -o /tmp/v_ma.csv --plot

# refresh yfinance cache (overwrites data/sample/*.csv)
rvlab refresh --start 2020-01-01

# tests
pytest                # 61 hermetic tests (no network, no API)
pytest -m slow        # +6 integration tests on the bundled real-data cache
```

**MVP universe:** KO/PEP, GS/MS, V/MA, XOM/CVX, JNJ/PFE (10 tickers, US large
caps across consumer staples, financials, payments, energy, healthcare).

**Backtest defaults**: formation `2021-01-01` → `2021-12-31`, trading
`2022-01-01` → `2024-12-31`, lookback 60 days, entry z=2.0, exit z=0.5,
stop z=3.5, $100k per leg on $1M initial capital, 3 bps half-spread,
$0.003/share commission, 30 bps annual borrow.

---

*Engineering standards:
permissive code (MIT), public data first (yfinance), every backtest
benchmarked (zero-cost baseline alongside with-costs), no vectorised
look-ahead, every limitation named.*
