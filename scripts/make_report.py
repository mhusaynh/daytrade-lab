"""Regenerate the auto-generated tables in REPORT.md from reports/*.csv.
The hand-written commentary outside the AUTO markers is preserved."""
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "reports"
START, END = "<!-- AUTO:START -->", "<!-- AUTO:END -->"


def p(x):
    return "–" if pd.isna(x) else f"{x:+.1%}"


def table(df, cols, fmts):
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    rows = ["| " + " | ".join(fmts.get(c, str)(r[c]) for c in cols) + " |" for _, r in df.iterrows()]
    return head + "\n".join(rows) + "\n"


def build() -> str:
    s = pd.read_csv(R / "summary.csv")
    port = pd.read_csv(R / "portfolio.csv")
    meta = json.loads((R / "results.json").read_text())
    ins = pd.read_csv(R / "in_sample_best.csv")
    f2 = lambda x: "–" if pd.isna(x) else f"{x:.2f}"
    out = [f"_Generated {meta['run_at'][:16]} · universe {', '.join(meta['universe'])} · "
           f"walk-forward {meta['setups']}_\n"]
    for iv in ["1h", "5m"]:
        pp = port[port.interval == iv]
        days = int(pp.days.max())
        out.append(f"\n### {iv} bars · equal-weight across 8 symbols · out-of-sample · base costs ({days} trading days)\n")
        out.append(table(pp, ["strategy", "net_return", "sharpe", "t_stat", "max_drawdown"],
                         {"net_return": p, "max_drawdown": p, "sharpe": f2, "t_stat": f2}))
        for cost in ["base", "stressed"]:
            g = s[(s.interval == iv) & (s.costs == cost)]
            agg = g.groupby("strategy").agg(
                net_return=("net_return", "median"), gross_return=("gross_return", "median"),
                sharpe=("sharpe", "median"), beats_bh=("sharpe", "size"),
                max_drawdown=("max_drawdown", "median"), win_rate=("win_rate", "median"),
                trades=("trades", "median"), turnover=("turnover_per_day", "median"),
                costs_pct=("costs_pct", "median")).reset_index()
            bh = g[g.strategy == "buy_hold"].set_index("symbol")
            beats = {}
            for k, gg in g.groupby("strategy"):
                gg = gg.set_index("symbol")
                beats[k] = int((gg.sharpe > bh.sharpe.reindex(gg.index)).sum()) if k != "buy_hold" else "–"
            agg["beats_bh"] = agg.strategy.map(beats)
            agg["pos_net"] = agg.strategy.map(g.groupby("strategy").net_return.apply(lambda x: f"{(x > 0).sum()}/8"))
            order = ["buy_hold", "orb", "vwap_mr", "momentum", "ml_gbm"]
            agg = agg.set_index("strategy").loc[[o for o in order if o in agg.strategy.values]].reset_index()
            out.append(f"\n**Per-symbol medians, {cost} costs** (beats_bh = symbols where OOS Sharpe > buy & hold; pos_net = symbols with positive net return)\n\n")
            out.append(table(agg, ["strategy", "net_return", "gross_return", "sharpe", "max_drawdown", "win_rate",
                                   "trades", "turnover", "costs_pct", "pos_net", "beats_bh"],
                             {"net_return": p, "gross_return": p, "max_drawdown": p, "costs_pct": p,
                              "sharpe": f2, "win_rate": lambda x: "–" if pd.isna(x) else f"{x:.0%}",
                              "trades": lambda x: f"{x:.0f}", "turnover": f2, "beats_bh": str, "pos_net": str}))
    out.append("\n### In-sample (parameters picked on all data) vs walk-forward OOS Sharpe, base costs\n\n")
    oos = s[s.costs == "base"][["symbol", "interval", "strategy", "sharpe"]]
    m = ins.merge(oos, on=["symbol", "interval", "strategy"])
    g = m.groupby(["interval", "strategy"]).agg(in_sample=("is_sharpe", "median"), oos=("sharpe", "median")).reset_index()
    out.append(table(g, ["interval", "strategy", "in_sample", "oos"], {"in_sample": f2, "oos": f2}))
    best = s[(s.costs == "base") & (s.strategy != "buy_hold")].sort_values("t_stat", ascending=False).head(5)
    out.append("\n### Best five individual OOS results (base costs) - read with the multiple-testing caveat\n\n")
    out.append(table(best, ["interval", "symbol", "strategy", "net_return", "sharpe", "t_stat", "trades", "params"],
                     {"net_return": p, "sharpe": f2, "t_stat": f2, "trades": str,
                      "params": lambda x: f"`{x}`"}))
    return "".join(out)


if __name__ == "__main__":
    rp = ROOT / "REPORT.md"
    body = build()
    text = rp.read_text() if rp.exists() else f"# Results\n\n{START}\n{END}\n"
    text = re.sub(re.escape(START) + ".*?" + re.escape(END), START + "\n" + body + "\n" + END, text, flags=re.S)
    rp.write_text(text)
    print(body if "--print" in sys.argv else "REPORT.md updated")
