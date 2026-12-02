# daytrade-lab

**Can a retail day-trading bot beat buy-and-hold after costs? I built the infrastructure to test that
honestly. Across 13 strategy ideas (22 portfolio-level tests) and up to 21 years of out-of-sample data, the answer was no.**

An event-driven backtesting engine, a walk-forward research pipeline, risk controls, a paper-trading
bot (Alpaca paper API) and a Streamlit dashboard for US stocks and ETFs. It's a quant research and
engineering project, not investment advice.

![Day-trading strategies vs buy & hold](docs/intraday_5y.png)

## Key findings

| Question | Result |
|---|---|
| Do classic intraday strategies make money after costs? | **No.** On 5-minute bars, out-of-sample Jan 2022 – Nov 2026, equal weight across 8 symbols: opening-range breakout **−3.8%/yr**, breakout with gap/volume filter **−0.7%/yr**, intraday momentum **−4.8%/yr**. Buy & hold made **+17.1%/yr**. Every strategy was worse under stressed costs. |
| Why do they fail? | Gross edges are about zero, while costs take **3–6% of capital** over the period for the filtered breakout and **13–32%** for the others. The more a strategy trades, the more it loses. |
| Does ML help? | It overfits. A gradient-boosting model scored an **in-sample Sharpe of 4.6** but **−1.2 out-of-sample** (1h bars). |
| How much edge survives costs? | **None of the intraday edges cover even today's costs.** Their break-even cost multiple (gross edge ÷ costs) is 0.2–0.7×. Slow strategies survive costs (trend filter 13×), but once market exposure is removed their alpha isn't statistically significant (all \|t\| < 1.6). |
| Does forcing longer holds help? | Yes, as the controllable lever. The same daily ML model went from +5.6%/yr (min hold 1 day, 58× turnover) to +8.7%/yr (min hold 20 days, 24× turnover), but still trails buy & hold. |
| What about holding for longer? | Better, but still below buy & hold on return. A 200-day trend filter made **+8.1%/yr against +10.7%** for buy & hold (2006–2026), with less than half the maximum drawdown (−25% vs −55%). |

![Edge survival](docs/edge_survival.png)

![The overfitting gap](docs/overfitting_gap.png)

Full methodology, tables and caveats are in **[REPORT.md](REPORT.md)**.

## What makes the evaluation trustworthy

- **No look-ahead.** A decision made at bar *t*'s close fills at bar *t+1*'s open. Truncation tests
  re-run every strategy on cut-off data and assert that all earlier decisions and fills are identical.
  These tests caught two real bugs during development.
- **Realistic costs.** Per-symbol bid/ask half-spread, slippage, √(size/volume) market impact, SEC §31
  and FINRA TAF fees, and a stressed-cost scenario.
- **Walk-forward evaluation.** Parameters and models are fit only on past windows, then frozen for the
  next unseen window. The in-sample vs out-of-sample gap is reported, not hidden.
- **Purged walk-forward.** ML training windows end with a gap before each test window, so no training label overlaps the test period.
- **Edge-survival audit.** Each strategy reports gross edge, costs and the break-even cost multiple. Multi-day strategies are measured as market-adjusted alpha, in excess of cash.
- **Multiple-testing awareness.** 22 portfolio-level tests were run, and results are judged against a Bonferroni-style
  bar using the probabilistic Sharpe ratio.
- **Backtest = live.** The paper-trading loop uses the same `Trader` class as the backtester. A test
  shows it produces exactly the same fills.
- **Data checks.** Alpaca IEX bars are split-adjusted, validated against a second source (within
  1 bp), and IEX volume is rescaled to the consolidated tape.

## Architecture

```
daytrade_lab/
  engine.py        event loop: fills at the next open, mark-to-market at the close
  execution.py     spread / slippage / impact / fee model      (config.py: CostModel, RiskConfig)
  risk.py          Trader = strategy + RiskManager (sizing, daily loss limit, kill switch)
  strategies/      ORB, filtered ORB, VWAP mean reversion, momentum, ML (GBM), buy & hold
  walkforward.py   fold construction, parameter selection on train windows, stitched OOS
  daily.py         daily-bar portfolio backtester for multi-day ETF strategies
  metrics.py       Sharpe, drawdown, win rate, turnover, costs
  live/            PaperRunner, LocalSimBroker, AlpacaPaperBroker (paper endpoint only)
dashboard.py       Streamlit: research results + live paper-trading monitor with kill-switch button
scripts/           data fetch, research rounds 1-3, simulation, paper trading, report + figures
tests/             24 tests: look-ahead, causality, costs, risk limits, live == backtest
```

| Risk control | Behaviour |
|---|---|
| Position sizing | Risk-per-trade sizing when there's a stop, else a fixed fraction, with a 1× gross leverage cap |
| Daily loss limit | At −2% on the day: flatten and stop trading until tomorrow |
| Kill switch | At −10% from peak, or when a `state/KILL` file / dashboard button is used: flatten and halt |
| Session rules | No new entries near the close; always flat before the close |

## Quick start

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                       # 24 tests
python scripts/fetch_data.py              # yfinance bars (1h ~2 yrs, 5m ~60 days)
python scripts/run_research.py            # round 1: walk-forward, 4 intraday strategies
python scripts/research_ideas.py          # round 2: multi-day ETF ideas + lower-cost variants
python scripts/long_retest.py             # round 3: 5 years of 5m bars (needs Alpaca data, ~1 h)
python scripts/round4.py && python scripts/round4.py --alpha   # round 4: min-hold, purged ML, edge survival
python scripts/make_report.py && python scripts/make_figures.py
streamlit run dashboard.py                # http://localhost:8501
```

Five years of 5-minute bars come from Alpaca's free IEX feed. It needs a free paper account with the
keys in `.env` (see `.env.example`):

```bash
python scripts/fetch_data.py --source alpaca --start 2021-01-01 --intervals 5m
```

### Paper trading (never real money)

```bash
python scripts/paper_trade.py --strategy orb --symbol SPY --replay-days 5            # offline replay
python scripts/paper_trade.py --strategy orb_filtered --symbol SPY --broker localsim # live bars, simulated fills
python scripts/paper_trade.py --strategy orb_filtered --symbol SPY --broker alpaca_paper
```

**Fill audit.** On Alpaca, every order logs the IEX bid/ask at submission and the actual fill, so
`python scripts/fill_audit.py` can compare real execution cost with the backtest's cost model.
`--until-close` waits for the open, trades one session and exits. `scripts/paper_schedule.sh install`
optionally runs that every weekday via launchd (`uninstall` removes it).

`paper=True` is hard-coded. The broker also refuses to start unless the endpoint is
`paper-api.alpaca.markets` and the account number is a `PA…` paper account. There is no live-trading
code path.

## Limitations

- Stops are evaluated on bar closes, and there are no partial fills, queue position, halts or
  short-borrow fees. Real execution is usually worse than a model.
- IEX and yfinance data aren't institutional-grade. The universe of 8 large US names was chosen with
  hindsight.
- One market regime per test window. Results can differ in other periods.

## Disclaimer

Educational research only. Nothing here is investment advice, and past or simulated performance does
not predict future results.

## License

MIT, see [LICENSE](LICENSE).
