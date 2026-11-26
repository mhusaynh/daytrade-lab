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
ax.text(0, -0.16, "8 US stocks/ETFs, equal weight · 5-min bars, walk-forward Jan 2022 – Nov 2026",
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
ax.bar([i - 0.2 for i in x], g.is_sharpe, width=0.4, label="In-sample (settings picked on all data)", color="#cbd5e1")
ax.bar([i + 0.2 for i in x], g.sharpe, width=0.4, label="Walk-forward out-of-sample", color="#2563eb")
ax.axhline(0, color="black", lw=0.6)
ax.set_xticks(list(x), ["ORB", "VWAP rev.", "Momentum", "ML (GBM)"])
ax.set_ylabel("Median Sharpe (8 symbols)")
ax.set_title("The overfitting gap (1h bars, net of costs)", loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "overfitting_gap.png")
print("wrote", [p.name for p in OUT.glob("*.png")])
