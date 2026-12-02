# Results report: daytrade-lab

**Bottom line: none of the four intraday strategies beat buy-and-hold out-of-sample after costs.** Round 2 (below)
tested seven more ideas. The best, a 200-day trend filter, made +8.0% a year against +10.7% for buy-and-hold, with less than half the drawdown. Round 3 re-tested day trading on about 5 years of 5-minute
data (out-of-sample Jan 2022 – Oct 2026, one symbol to Nov). Every intraday strategy lost money: the filtered breakout made −0.7% a year, while buy-and-hold made +17.1% a year.
Round 4 (below) measured how much of each edge survives costs. No intraday edge survives doubled
costs, and only one covers today's costs (filtered breakout on 1h bars, 1.3×, which did not hold up on the longer 5m test). No
multi-day strategy has a statistically significant positive alpha once market exposure is removed.

_Corrected on 2 Dec 2026: see [Corrections](#corrections-2-dec-2026)._

On the main test (1-hour bars, 471 out-of-sample trading days, 8 US stocks/ETFs, Jan 2025–Nov 2026),
every strategy lost money net of costs. Buy-and-hold on the same days made about +21%. Under
stressed costs every strategy lost money on every symbol. This matches the general evidence on
retail day trading. A system that reports it honestly is the useful result here.

Nothing in this report is investment advice.

## How the test works

* **Data.** Real yfinance bars, regular session only. 1h bars from Dec 2023 to Nov 2026 (724 full
  days). 5m bars only for the last 59 days, because that's all yfinance serves (out-of-sample: 15 Oct – 25 Nov 2026).
* **No look-ahead.** A decision at bar *t*'s close fills at bar *t+1*'s open. Tests re-run every
  strategy on truncated data and check that all earlier decisions and fills are identical. They also
  check that the ML features are causal and that the live paper loop produces exactly the same fills
  as the backtest.
* **Costs.** Bid/ask half-spread (0.5–1.5 bps by symbol), 1 bp slippage, √(size/volume) impact,
  SEC and FINRA TAF fees, and $0 commission (Alpaca). **Stressed** costs use 2× spread, 3 bps
  slippage and $0.005/share commission with a $1 minimum.
* **Walk-forward.** For 1h: train on 252 days, pick parameters by net Sharpe, trade the next 63 days
  with them frozen, then roll forward (8 folds). For 5m: train 30, test 10 (3 folds). The ML model is
  trained only on each train window.
* **Risk.** 1× gross leverage, risk-per-trade sizing when there is a stop, max 6 trades per day,
  flat before the close, a −2% daily loss limit, and a −10% drawdown kill switch.
* **Baseline.** Buy-and-hold over exactly the same out-of-sample days. It holds overnight, which is
  where much of the equity premium is earned. Intraday strategies never collect that.

## What the numbers say

1. **Costs decide the outcome.** Median *gross* returns (before costs) were close to zero for ORB
   (−1.1%), momentum (−2.0%) and ML (−1.1%). Costs then took 3.8%, 9.3% and 21.6% of capital. There
   is no edge before costs, so even cheap execution cannot rescue these strategies. The higher the
   turnover, the bigger the loss: the ML strategy turned over 2.5× its equity per day.
2. **The ML model shows classic overfitting.** Training and testing on the same data gives an in-sample
   Sharpe of **4.6** (1h) and **7.7** (5m). Walk-forward out-of-sample Sharpe is **−1.2** and **−5.0**.
   Results like the in-sample ones are what most backtests posted online report.
3. **VWAP mean reversion** lost money even before costs (gross −8.9%). Fading moves away from VWAP
   at hourly resolution meant fighting trends.
4. **ORB on 5m bars looks "better than buy-and-hold"** (median +0.2%, beats it on 5 of 8 symbols).
   That is only because the market fell during those 28 days and ORB is mostly flat. The equal-weight
   ORB portfolio returned −0.0% with t = −0.05. This is not evidence of an edge.
5. **Multiple testing.** 4 strategies × 8 symbols × 2 bar sizes × 2 cost models, plus parameter grids.
   With that many tests, a few results with t ≈ 1 are expected by chance. The best single result
   (5m NVDA ORB, Sharpe 3.4) has t = 1.15 over 28 days, which is not significant. No result here
   would survive a multiple-testing correction.

## Limitations

* The 5m sample is only 28 out-of-sample days. Keep running `scripts/fetch_data.py` (the cache
  grows), or use Alpaca IEX history once paper keys exist, then re-run.
* With 1h bars, ORB and VWAP are coarse. A 60-minute opening range is the shortest possible. Real
  ORB implementations use 5–30 minutes, which only the short 5m sample can test.
* Stops are evaluated on bar closes. Fills assume the next bar's open plus a cost model. There are no
  partial fills, borrow fees, halts or queue effects. Real execution is usually *worse* than a model.
* yfinance volumes and prices are not institutional-grade. Bars are not dividend-adjusted, which
  slightly understates buy-and-hold.
* One market regime (2024–2026). Results can differ in other periods. That cuts both ways, and is
  why out-of-sample length matters more than in-sample Sharpe.

## What would be worth trying next (as research, not a promise)

* A longer 5m/1m history via Alpaca IEX, then re-test ORB with 5–15 minute ranges.
* Lower turnover: trade only when the predicted move is larger than the round-trip cost (a cost-aware
  ML threshold), or use daily-horizon signals instead of intraday ones.
* A deflated Sharpe ratio or White's Reality Check, to measure data-mining bias formally.
* Paper trade the least-bad candidate for several weeks and compare paper fills against backtest
  assumptions (slippage audit). That comparison is the real test of the cost model.

## Round 4: turnover as a design limit, purged ML, and edge survival (2 Dec 2026)

`scripts/round4.py` writes `reports/round4/`, and `--alpha` adds the market-adjusted analysis.
This round follows three audit suggestions:
- **Make turnover a design limit.** Strategies get a minimum holding period, so a model is never
  rewarded just for trading often.
- **Purged walk-forward for ML.** A gap is left between training and test windows, so no training
  label overlaps the test period.
- **Measure how much gross edge survives higher costs,** reported as a **break-even cost multiple**:
  gross edge ÷ trading costs, assuming the same trades with costs scaled. Below 1× means the edge
  doesn't even cover today's costs; at least 2× means it survives doubled costs.

### A) Minimum holding period on daily bars (7 ETFs, out-of-sample Nov 2008 – Nov 2026, 18 years)

The ML model is a pooled gradient-boosting model predicting the 5-day return. Training is
walk-forward (3 years train, 6 months test) with a **12-day purge/embargo gap**. It goes long when
P(up) > 53%, and it's long-only with idle money in cash (SHY).

| Strategy | CAGR | Sharpe | Max DD | Turnover/yr | CAGR at 2× costs |
|---|---|---|---|---|---|
| *SPY buy & hold* | *+13.6%* | *0.78* | *−33.7%* | *0* | *+13.6%* |
| *Equal-weight 7-ETF buy & hold* | *+10.6%* | *0.76* | *−26.8%* | *0* | *+10.6%* |
| ML daily, **min hold 1 day** | +5.6% | 0.58 | −22.9% | 58× | +4.3% |
| ML daily, **min hold 5 days** | +7.0% | 0.68 | −22.8% | 44× | +6.0% |
| ML daily, **min hold 20 days** | **+8.7%** | **0.76** | −24.3% | 24× | +8.1% |
| Donchian 20/10 breakout, min hold 5 days | +4.7% | 0.66 | −17.9% | 18× | +4.3% |

**The minimum hold works as intended.** Forcing the same ML model to hold longer cut turnover from 58×
to 24× a year and raised the return from +5.6% to +8.7% (Sharpe 0.58 → 0.76). Only about
0.7 points of that 3.1-point gain is saved costs. The longer hold also kept the model invested more of the
time (61% → 80%), and after removing market exposure its net alpha went from −0.9% to +0.7% a year, neither
significant. Even the best version still trails buy & hold.

### B) Does the purge gap matter?

| Model | Without gap (leaky) | With purge gap |
|---|---|---|
| ML daily (5-day labels, min hold 5 days) | +7.4%/yr, Sharpe 0.70 | +7.0%/yr, Sharpe 0.68 (12-day gap) |
| ML intraday (1h bars, 8 symbols) | −10.6%/yr, Sharpe −2.38 | −10.1%/yr, Sharpe −2.34 (5-day gap) |

As expected, the leaky split flatters the daily model, though only slightly (+0.4%/yr), because its
labels overlap the test window by just a few days. The intraday model barely changes, because its
labels never cross into the next day. It still loses about 10% a year either way, so leakage wasn't
what made it fail.

### C) Edge survival: is there any edge to survive?

For the multi-day strategies, raw gross return mostly comes from simply being invested in the
market. So each strategy's daily returns, **in excess of cash**, are regressed on its benchmark's,
and the leftover intercept (**alpha**) is the real edge.

| Strategy | Gross alpha/yr | Costs/yr | **Break-even cost multiple** | Net alpha/yr | t-stat (net) |
|---|---|---|---|---|---|
| GTAA-5 trend | +1.7% | 0.07% | **23.9×** | +1.6% | 1.03 |
| SPY 200-day trend | +2.9% | 0.22% | **13.3×** | +2.7% | 1.29 |
| RSI(2) reversion | +2.2% | 0.62% | **3.5×** | +1.6% | 1.13 |
| Donchian breakout (min hold 5d) | +1.2% | 0.37% | **3.3×** | +0.9% | 0.60 |
| ML daily, min hold 20d | +1.3% | 0.51% | **2.5×** | +0.7% | 0.55 |
| ML daily, min hold 5d | +0.9% | 0.90% | **1.0×** | +0.0% | 0.02 |
| ML daily, min hold 1d | +0.4% | 1.20% | **0.3×** | −0.9% | −0.56 |
| Overnight only | +2.4% | 8.27% | **0.3×** | −5.9% | −2.95 |
| Dual momentum | −0.2% | 0.08% | **0** (no gross alpha) | −0.3% | −0.12 |

Intraday strategies have little market exposure, so their gross P&L is used directly:

| Intraday strategy | Gross/yr | Costs/yr | **Break-even cost multiple** |
|---|---|---|---|
| ORB, 5m (4.8 yrs) | +1.7% | 5.0% | **0.34×** |
| ORB + gap/volume filter, 5m | +0.2% | 1.0% | **0.24×** |
| Momentum, 5m | +0.9% | 5.1% | **0.18×** |
| ML (purged), 1h | +3.7% | 12.6% | **0.29×** |
| Low-turnover ML, 1h | +6.3% | 8.6% | **0.73×** |
| ORB + gap/volume filter, 1h (1.9 yrs) | +0.5% | 0.4% | **1.30×** |
| ORB, 1h | −0.4% | 2.5% | **0** (no gross edge) |
| Momentum, 1h | −0.4% | 5.1% | **0** (no gross edge) |
| VWAP reversion, 1h | −5.2% | 2.0% | **0** (no gross edge) |

![Edge survival](docs/edge_survival.png)

**Findings**

1. **No intraday strategy survives doubled costs, and all but one fail at today's.** The exception is the
   filtered breakout on 1h bars (1.30×): about +0.1% a year net over 1.9 years, with no statistical weight
   (Sharpe 0.29). The same rule on 4.8 years of 5m bars is 0.24×. Costs are the clearest single explanation
   of why the day-trading bot wasn't profitable here.
2. **Several slow strategies keep their edges after costs** (trend 13×, GTAA 24×), but those edges are small
   and **not statistically significant**. The best positive net alpha has t = 1.29, compared with roughly 3
   needed after about 22 tests. Dual momentum has no gross alpha at all. Overnight-only is negative after
   costs (t = −2.95, just short of that bar). Surviving costs is necessary but not sufficient.
3. **Turnover is the controllable lever.** Within a single model, the break-even multiple went from
   0.3× (min hold 1 day) to 1.0× (5 days) to 2.5× (20 days).
4. **Purging is good hygiene but changed little here.** The losses came from costs, not leakage.

**Conclusion after four rounds:** across 13 strategy ideas and 22 portfolio-level tests, none shows a
statistically reliable edge after costs. No intraday edge survives doubled costs, and only one, on a
short sample, covers today's. Several slower strategies survive costs, but none has a significant positive
alpha and none beat buy & hold on return. Not
investment advice.

## Round 3: day trading re-tested on 5 years of 5-minute data (26 Nov 2026)

`scripts/long_retest.py` writes `reports/long/`.
The data is Alpaca IEX 5-minute bars from Jan 2021 to Nov 2026, split-adjusted, for 8 symbols.
Prices match yfinance to within 1 bp. Volume is rescaled from the IEX share (2–5%) to the whole
market, so the impact cost isn't overstated. Walk-forward: settings are chosen on the previous 252
days, then frozen for the next 63 days (19 folds). The **out-of-sample period is Jan 2022 – Oct 2026
(1,193–1,197 trading days per symbol)**, about 4.8 years and 40× more 5-minute data than before.

**Coverage note.** Seven symbols end on 27–28 Oct 2026. AMZN has more incomplete days, so its windows are
shifted (8 Feb 2022 – 25 Nov 2026). The combined portfolio below spans 1,218 days, and its last 21 are AMZN
alone, so it misses the November 2026 sell-off for the other seven. Stopping at 27 Oct changes little:
buy & hold +17.5% a year, ORB −3.9%, filtered ORB −0.7%, momentum −4.7%.

| Strategy (equal-weight, 8 symbols) | Return per year | Total | Sharpe | t-stat | Max drawdown | Stressed-cost return per year |
|---|---|---|---|---|---|---|
| *Buy & hold* | ***+17.1%*** | *+115%* | *0.74* | *1.62* | *−38.3%* | – |
| Opening-range breakout (ORB) | −3.8% | −17.2% | −0.91 | −2.00 | −18.6% | −10.4% |
| ORB + gap/volume filter | −0.7% | −3.4% | −0.44 | −0.96 | −5.4% | −2.1% |
| Intraday momentum | −4.8% | −21.2% | −0.69 | −1.52 | −24.6% | −11.5% |

Return by calendar year (base costs):

| | 2022 | 2023 | 2024 | 2025 | 2026 (to Nov) |
|---|---|---|---|---|---|
| Buy & hold | −37.2% | +72.5% | +46.1% | +18.8% | +14.1% |
| ORB | −2.0% | −5.3% | −2.4% | −5.6% | −3.3% |
| ORB + filter | +0.4% | −1.3% | −2.3% | −0.6% | +0.4% |
| Momentum | +1.8% | −8.0% | −7.8% | −2.7% | −6.0% |

**Findings**

1. **With more data, none of the three day-trading strategies was profitable.** All three lost money over about five
   years, and all three lost more with higher costs. The breakout strategy's slightly positive
   results earlier (28 days of 5m data, and 1.9 years of 1h data) did not hold up.
2. **The filter was the least bad.** It cut losses to about −0.7% a year by trading about 80% less
   (around 200 trades per symbol instead of 800–1,000). But it lost in 3 of the 5 years and never made
   more than +0.4% in a year. The filter mainly cuts costs; it doesn't add an edge.
3. **ORB on NVDA and TSLA was positive before costs, and costs took most of it.** Unfiltered ORB made
   +31% (NVDA) and +42% (TSLA) gross over 4.8 years. Costs of about 18–24% of capital brought that down
   to +13% and +19% net, or about +3% a year, and under stressed costs both went negative. Neither
   net result is significant (t = 0.8 and 0.9). Picking these two of eight is hindsight. NVDA rose 645% over
   the period, but TSLA rose only 6%, so a strong trend doesn't explain both.
4. **Momentum on NVDA** (+6.1% a year net) is the single best line, but it's one result out of 24,
   isn't statistically significant (t = 0.91), and turns negative under stressed costs.
5. **The opportunity cost is large.** Buy & hold made +115% in the same period. Any day-trading
   strategy here would have spent nearly five years earning about nothing, or losing.

**Conclusion after three rounds:** this project found no profitable day-trading strategy for a retail
account, and the result is now well supported by about 5 years of out-of-sample data. That's a valid
and useful research result. Not investment advice.

## Round 2: seven new ideas (26 Nov 2026)

`scripts/research_ideas.py` writes `reports/ideas*.csv`.
Five **multi-day** ETF strategies ran on 21 years of daily data (Jan 2006 – Nov 2026), using fixed
textbook settings, so nothing was tuned on this data. Two **lower-cost intraday** variants ran on 1h
bars with the same walk-forward as round 1. All figures are net of costs. Idle cash sits in SHY
(1–3 year Treasuries), and prices include dividends.

| Idea | Yearly return (CAGR) | Sharpe | Max drawdown | Stressed-cost CAGR | CAGR 2006–15 | CAGR 2016–26 |
|---|---|---|---|---|---|---|
| *SPY buy & hold (baseline)* | ***+10.7%*** | *0.63* | *−55.2%* | *+10.7%* | *+7.2%* | *+14.1%* |
| *60/40 SPY/bonds (baseline)* | *+8.3%* | ***0.77*** | *−31.4%* | *+8.3%* | *+7.3%* | *+9.2%* |
| **Trend: hold SPY only above its 200-day average** | **+8.0%** | 0.72 | −24.5% | +7.6% | +5.8% | +10.2% |
| GTAA-5 multi-asset trend | +6.2% | 0.71 | **−14.1%** | +6.1% | +6.1% | +6.3% |
| Dual momentum SPY/EFA/bonds | +6.1% | 0.45 | −39.9% | +5.9% | +6.7% | +5.6% |
| RSI(2) short-term mean reversion | +4.6% | 0.71 | −14.9% | +3.3% | +5.2% | +4.0% |
| Overnight-only SPY (buy close, sell open) | −0.5% | 0.01 | −45.0% | −16.6% | −2.2% | +1.0% |
| ORB + gap/volume filter (1h, 1.9 yrs OOS) | +0.2% | 0.29 | −1.1% | −0.1% | – | – |
| Low-turnover ML (1h, 1.9 yrs OOS) | −2.4% | −0.33 | −8.5% | −12.7% | – | – |

**Findings**

1. **No idea beat simply buying and holding SPY on return.** The most profitable new idea was the
   **200-day trend filter**, at +8.0% a year against +10.7% for buy-and-hold. It was fully in cash for the
   2008–09 crash and mostly out of the 2020 and 2022 falls (in for about 30% and 22% of those
   days), which cut the worst drawdown from −55% to −25%. It also missed
   many rebounds, so it earned less overall.
2. **On risk-adjusted return, a plain 60/40 portfolio did as well as or better than every idea**
   (Sharpe 0.77, no trading). The trend, GTAA and RSI(2) strategies all reached a Sharpe around
   0.71–0.72. Being smart didn't add much over being diversified.
3. **There is no general fading.** RSI(2) (+5.2% → +4.0% a year) and dual momentum (+6.7% → +5.6%) earned
   less in 2016–26 than in 2006–15. Trend (+5.8% → +10.2%), GTAA (+6.1% → +6.3%) and overnight-only
   (−2.2% → +1.0%) earned more, though SPY rose further still (+7.2% → +14.1%).
4. **Turnover still decides everything intraday.** Filtering the breakout strategy cut its trades by
   about 77% (median 220 down to 50 per symbol) and turned a −5.2% loss into roughly break-even (+0.2% a year). That's a real
   improvement, but it's still about zero, and it turns negative under stressed costs. The
   low-turnover ML still traded about 400 times per symbol and lost money. Making it "more
   confident" didn't reduce trading nearly enough.
5. **Overnight-only** is a famous effect, but buying at the close and selling at the open every day
   costs about 8% a year at retail costs, which more than eats it.
6. **Statistics.** 15 portfolio-level ideas have now been tested across both rounds. With so many
   tries, a result needs P(Sharpe > 0) ≥ 99.67% to count. Trend (99.93%), GTAA (99.94%) and RSI(2)
   (99.91%) clear that bar, as does buy-and-hold itself (99.78%). That shows their returns were
   reliably positive (cash interest included), not that they beat the market. Nothing intraday comes close.
7. **Longer check, 1994–2026 (SPY only, 33 years).** Buy & hold: +10.6% a year, Sharpe 0.63.
   Trend: +8.3%, Sharpe 0.71. RSI(2): +5.5%, Sharpe 0.83. Same picture: lower returns but smoother.

**Overall verdict:** the more profitable direction is **holding for longer and trading less**, not day
trading. Even so, the best idea earns less than buy-and-hold. What it buys you is much smaller
crashes. Whether that trade-off is worth it is a personal decision, and nothing here is investment
advice.

## Corrections (2 Dec 2026)

Checking the published text against the result files found these mistakes. No result file changed.

1. "Every intraday break-even multiple is below 1×" was false. Filtered ORB on 1h bars is 1.30× and had been left
   out of the table and chart, as had 1h ORB, 1h momentum and dual momentum (all 0).
2. "No multi-day alpha has |t| above 1.3" ignored overnight-only (t = −2.95).
3. Overnight-only's two sub-periods were swapped, and "edges look weaker in recent years" was wrong in general.
4. The trend filter returns +8.0% a year (8.05% before rounding), not +8.1%.
5. TSLA was called one of the two strongest-trending stocks. It rose 6%.
6. The round 3 period was given as 1,218 days to Nov 2026 for all symbols. See the coverage note there.
7. The longer minimum hold was credited mostly to fewer trades. Saved costs are under a quarter of the gain.
8. The README said every strategy has a truncation test. The daily ML model does not.

## Round 1 results (auto-generated by `scripts/make_report.py`)

<!-- AUTO:START -->
_Generated 2026-11-26T09:54 · universe SPY, QQQ, IWM, AAPL, MSFT, NVDA, AMZN, TSLA · walk-forward {'1h': {'train': 252, 'test': 63}, '5m': {'train': 30, 'test': 10}}_

### 1h bars · equal-weight across 8 symbols · out-of-sample · base costs (471 trading days)
| strategy | net_return | sharpe | t_stat | max_drawdown |
|---|---|---|---|---|
| buy_hold | +20.9% | 0.53 | 0.72 | -26.7% |
| orb | -5.2% | -1.58 | -2.16 | -6.7% |
| vwap_mr | -13.6% | -1.92 | -2.62 | -13.8% |
| momentum | -9.2% | -0.66 | -0.91 | -14.3% |
| ml_gbm | -18.8% | -2.38 | -3.25 | -19.5% |

**Per-symbol medians, base costs** (beats_bh = symbols where OOS Sharpe > buy & hold; pos_net = symbols with positive net return)

| strategy | net_return | gross_return | sharpe | max_drawdown | win_rate | trades | turnover | costs_pct | pos_net | beats_bh |
|---|---|---|---|---|---|---|---|---|---|---|
| buy_hold | +15.9% | +15.9% | 0.45 | -31.2% | 100% | 1 | 0.00 | +0.0% | 6/8 | – |
| orb | -6.1% | -1.1% | -0.93 | -8.8% | 45% | 220 | 0.38 | +3.8% | 1/8 | 1 |
| vwap_mr | -12.5% | -8.9% | -1.45 | -14.7% | 43% | 94 | 0.40 | +3.7% | 0/8 | 0 |
| momentum | -10.1% | -2.0% | -0.52 | -16.7% | 47% | 231 | 0.99 | +9.3% | 0/8 | 0 |
| ml_gbm | -20.9% | -1.1% | -1.17 | -23.6% | 48% | 600 | 2.54 | +21.6% | 2/8 | 1 |

**Per-symbol medians, stressed costs** (beats_bh = symbols where OOS Sharpe > buy & hold; pos_net = symbols with positive net return)

| strategy | net_return | gross_return | sharpe | max_drawdown | win_rate | trades | turnover | costs_pct | pos_net | beats_bh |
|---|---|---|---|---|---|---|---|---|---|---|
| buy_hold | +15.8% | +15.9% | 0.45 | -31.2% | 100% | 1 | 0.00 | +0.1% | 6/8 | – |
| orb | -9.7% | +0.7% | -1.87 | -11.2% | 41% | 188 | 0.36 | +8.8% | 0/8 | 0 |
| vwap_mr | -15.9% | -8.7% | -1.91 | -16.4% | 40% | 78 | 0.33 | +7.6% | 0/8 | 0 |
| momentum | -25.5% | -4.2% | -1.48 | -26.6% | 43% | 232 | 0.96 | +21.9% | 0/8 | 0 |
| ml_gbm | -43.0% | +0.6% | -2.87 | -44.3% | 42% | 579 | 2.43 | +43.5% | 0/8 | 0 |

### 5m bars · equal-weight across 8 symbols · out-of-sample · base costs (28 trading days)
| strategy | net_return | sharpe | t_stat | max_drawdown |
|---|---|---|---|---|
| buy_hold | -7.3% | -1.60 | -0.53 | -13.7% |
| orb | -0.0% | -0.14 | -0.05 | -1.3% |
| vwap_mr | -5.6% | -6.44 | -2.15 | -5.5% |
| momentum | -0.6% | -0.44 | -0.15 | -2.4% |
| ml_gbm | -7.8% | -9.41 | -3.14 | -7.1% |

**Per-symbol medians, base costs** (beats_bh = symbols where OOS Sharpe > buy & hold; pos_net = symbols with positive net return)

| strategy | net_return | gross_return | sharpe | max_drawdown | win_rate | trades | turnover | costs_pct | pos_net | beats_bh |
|---|---|---|---|---|---|---|---|---|---|---|
| buy_hold | -4.2% | -4.2% | -1.10 | -14.2% | 0% | 1 | 0.07 | +0.0% | 2/8 | – |
| orb | +0.2% | +1.0% | 0.20 | -2.7% | 43% | 22 | 0.61 | +0.4% | 5/8 | 5 |
| vwap_mr | -4.8% | -3.1% | -3.66 | -5.7% | 49% | 36 | 2.49 | +1.7% | 1/8 | 1 |
| momentum | -1.9% | -1.1% | -1.58 | -5.9% | 47% | 17 | 1.17 | +0.8% | 2/8 | 3 |
| ml_gbm | -10.4% | -2.8% | -4.99 | -11.9% | 44% | 154 | 10.68 | +6.9% | 1/8 | 2 |

**Per-symbol medians, stressed costs** (beats_bh = symbols where OOS Sharpe > buy & hold; pos_net = symbols with positive net return)

| strategy | net_return | gross_return | sharpe | max_drawdown | win_rate | trades | turnover | costs_pct | pos_net | beats_bh |
|---|---|---|---|---|---|---|---|---|---|---|
| buy_hold | -4.3% | -4.2% | -1.12 | -14.2% | 0% | 1 | 0.07 | +0.1% | 2/8 | – |
| orb | -0.9% | +1.0% | -1.07 | -2.8% | 40% | 22 | 0.61 | +1.0% | 3/8 | 4 |
| vwap_mr | -6.1% | -2.9% | -4.53 | -6.3% | 51% | 33 | 2.28 | +3.5% | 1/8 | 0 |
| momentum | -3.7% | -2.0% | -2.48 | -6.1% | 42% | 16 | 1.09 | +1.7% | 2/8 | 2 |
| ml_gbm | -19.1% | -2.4% | -9.25 | -19.7% | 36% | 153 | 10.54 | +15.1% | 1/8 | 1 |

### In-sample (parameters picked on all data) vs walk-forward OOS Sharpe, base costs

| interval | strategy | in_sample | oos |
|---|---|---|---|
| 1h | ml_gbm | 4.56 | -1.17 |
| 1h | momentum | -0.13 | -0.52 |
| 1h | orb | -0.39 | -0.93 |
| 1h | vwap_mr | -0.14 | -1.45 |
| 5m | ml_gbm | 7.72 | -4.99 |
| 5m | momentum | 0.25 | -1.58 |
| 5m | orb | 0.60 | 0.20 |
| 5m | vwap_mr | -1.17 | -3.66 |

### Best five individual OOS results (base costs) - read with the multiple-testing caveat

| interval | symbol | strategy | net_return | sharpe | t_stat | trades | params |
|---|---|---|---|---|---|---|---|
| 5m | NVDA | orb | +2.8% | 3.38 | 1.15 | 23 | `{"or_minutes": 60, "side": "both", "stop": "range"}` |
| 5m | AAPL | vwap_mr | +3.4% | 3.38 | 1.15 | 40 | `{"entry_z": 2.5, "exit_z": 0.5, "lookback": 60}` |
| 5m | NVDA | ml_gbm | +13.0% | 3.26 | 1.11 | 150 | `{"horizon_minutes": 60, "margin": 0.04}` |
| 5m | NVDA | momentum | +12.7% | 2.92 | 0.99 | 25 | `{"check_minutes": 30, "side": "both", "threshold": 0.005}` |
| 1h | TSLA | orb | +4.2% | 0.62 | 0.85 | 245 | `{"or_minutes": 60, "side": "both", "stop": "range"}` |

<!-- AUTO:END -->
