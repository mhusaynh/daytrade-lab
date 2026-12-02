"""Render the README figures (docs/*.png) from the saved research results."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
R, OUT = ROOT / "reports", ROOT / "docs"
OUT.mkdir(exist_ok=True)
COL = {"buy_hold": "#6b7280", "orb": "#2563eb", "orb_filtered": "#c2410c", "momentum": "#16a34a"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25})


def growth(path):
    s = pd.read_csv(path, index_col=0).iloc[:, 0]
    s.index = pd.to_datetime(s.index, utc=True)
    return s


# 1) Round 3: intraday strategies, ~5 years of 5-minute bars
fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
labels = {"buy_hold": "Buy & hold", "orb": "Opening-range breakout", "orb_filtered": "ORB + gap/volume filter",
          "momentum": "Intraday momentum"}
for k, lab in labels.items():
    s = growth(R / "long" / f"portfolio_{k}_base.csv")
    ax.plot(s.index, s.values, label=lab, color=COL[k], lw=2.2 if k == "buy_hold" else 1.6,
            ls=":" if k == "buy_hold" else "-")
ax.axhline(1, color="black", lw=0.6)
ax.set_title("Day-trading strategies vs buy & hold (out-of-sample, net of costs)", loc="left", fontsize=11)
ax.set_ylabel("Growth of $1")
ax.text(0, -0.16, "8 US stocks/ETFs, equal weight · 5-min bars, walk-forward Jan 2022 – Oct 2026 (last 21 days: AMZN only)",
        transform=ax.transAxes, fontsize=8, color="#555")
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "intraday_5y.png")

# 2) Round 2: multi-day ideas, 2006-2026
rets = pd.read_csv(R / "ideas_daily_returns.csv", index_col=0, parse_dates=True)
fig, axes = plt.subplots(2, 1, figsize=(8, 6), dpi=150, sharex=True, gridspec_kw={"height_ratios": [2, 1]})
pick = {"SPY buy & hold": "#6b7280", "60/40 SPY/IEF": "#9333ea", "Trend: SPY > 200d SMA": "#2563eb",
        "GTAA-5 trend (multi-asset)": "#16a34a"}
for c, col in pick.items():
    g = (1 + rets[c].dropna()).cumprod()
    axes[0].plot(g.index, g.values, label=c, color=col, lw=1.6, ls=":" if "buy" in c else "-")
    axes[1].plot(g.index, g / g.cummax() - 1, color=col, lw=1.2)
axes[0].set_yscale("log")
axes[0].set_ylabel("Growth of $1 (log)")
axes[0].set_title("Multi-day ETF strategies, 2006 – 2026 (net of costs)", loc="left", fontsize=11)
axes[0].legend(frameon=False, fontsize=8.5)
axes[1].set_ylabel("Drawdown")
axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
fig.tight_layout()
fig.savefig(OUT / "multiday_2006_2026.png")

# 3) In-sample vs out-of-sample Sharpe (overfitting)
ins = pd.read_csv(R / "in_sample_best.csv")
summ = pd.read_csv(R / "summary.csv")
m = ins.merge(summ[summ.costs == "base"][["symbol", "interval", "strategy", "sharpe"]], on=["symbol", "interval", "strategy"])
g = m[m.interval == "1h"].groupby("strategy")[["is_sharpe", "sharpe"]].median()
g = g.loc[["orb", "vwap_mr", "momentum", "ml_gbm"]]
fig, ax = plt.subplots(figsize=(6.5, 3.4), dpi=150)
x = range(len(g))
ax.bar([i - 0.2 for i in x], g.is_sharpe, width=0.4, label="In-sample (fitted and tested on the same data)", color="#cbd5e1")
ax.bar([i + 0.2 for i in x], g.sharpe, width=0.4, label="Walk-forward out-of-sample", color="#2563eb")
ax.axhline(0, color="black", lw=0.6)
ax.set_xticks(list(x), ["ORB", "VWAP rev.", "Momentum", "ML (GBM)"])
ax.set_ylabel("Median Sharpe (8 symbols)")
ax.set_title("The overfitting gap (1h bars, net of costs)", loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "overfitting_gap.png")
print("wrote", [p.name for p in OUT.glob("*.png")])

# 4) Round 4: break-even cost multiple (how many times today's costs the edge could absorb)
e = pd.read_csv(R / "round4" / "edge_survival.csv")
al = pd.read_csv(R / "round4" / "alpha.csv")
rows = []
pick_intraday = {"orb (5m)": "ORB, 5m", "orb_filtered (5m)": "ORB + filter, 5m", "momentum (5m)": "Momentum, 5m",
                 "ml_gbm (1h), gap 5d": "ML (purged), 1h", "ml_costaware (1h)": "Low-turnover ML, 1h",
                 "vwap_mr (1h)": "VWAP reversion, 1h", "orb_filtered (1h)": "ORB + filter, 1h",
                 "orb (1h)": "ORB, 1h", "momentum (1h)": "Momentum, 1h"}
for k, lab in pick_intraday.items():
    r = e[e.strategy == k].iloc[0]
    rows.append((lab, max(0.0, r.gross_yr) / r.cost_yr, "intraday"))
pick_daily = {"Overnight only (SPY)": "Overnight only", "ML daily, purged, min hold 1d": "ML daily, min hold 1d",
              "ML daily, purged (gap 12d), min hold 5d": "ML daily, min hold 5d",
              "ML daily, purged, min hold 20d": "ML daily, min hold 20d", "Donchian 20/10, min hold 5d": "Donchian breakout",
              "RSI(2) mean reversion": "RSI(2) reversion", "Trend: SPY > 200d SMA": "SPY 200-day trend",
              "GTAA-5 trend (multi-asset)": "GTAA-5 trend", "Dual momentum SPY/EFA/IEF": "Dual momentum"}
for k, lab in pick_daily.items():
    r = al[al.strategy == k].iloc[0]
    rows.append((lab, max(0.0, r.alpha_gross_yr) / r.cost_yr, "multi-day"))
df = pd.DataFrame(rows, columns=["label", "x", "kind"]).sort_values("x")
fig, ax = plt.subplots(figsize=(8, 6.6), dpi=150)
cap = 12
colors = ["#c2410c" if v < 1 else ("#ca8a04" if v < 2 else "#16a34a") for v in df.x]
ax.barh(df.label, df.x.clip(upper=cap), color=colors)
for i, v in enumerate(df.x):
    ax.text(min(v, cap) + 0.15, i, f"{v:.1f}x" if v < 100 else ">100x", va="center", fontsize=8)
ax.axvline(1, color="black", lw=1)
ax.axvline(2, color="black", lw=1, ls="--")
ax.text(1.05, -0.9, "1x", fontsize=7.5)
ax.text(2.05, -0.9, "2x", fontsize=7.5)
ax.set_ylim(-1.2, len(df) - 0.4)
ax.set_xlim(0, cap + 1.5)
ax.set_xlabel("Break-even cost multiple = gross edge ÷ trading costs\n(1x = today's costs; higher = more robust)")
ax.set_title("How much of each edge survives trading costs?", loc="left", fontsize=11)
ax.text(-0.3, -0.17, "Intraday: gross P&L vs costs. Multi-day: market-adjusted gross alpha (excess of cash) vs costs. "
        "Bars capped at 12x.\nSurviving costs is necessary, not sufficient: no multi-day strategy has a "
        "significant positive alpha (best t = 1.29).", transform=ax.transAxes, fontsize=7.5, color="#555", va="top")
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(OUT / "edge_survival.png")
print("wrote edge_survival.png")
