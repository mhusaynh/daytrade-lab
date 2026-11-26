"""Streamlit dashboard: research results + paper-trading monitor.

    .venv/bin/streamlit run dashboard.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")  # avoid thread oversubscription (sklearn/BLAS)

import json
import sqlite3
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
REPORTS, DB, KILL = ROOT / "reports", ROOT / "state" / "paper.db", ROOT / "state" / "KILL"
PALETTE = {"buy_hold": "#8a8f98", "orb": "#2f6fdf", "vwap_mr": "#d9822b", "momentum": "#2e9e6a", "ml_gbm": "#a14fc7"}

st.set_page_config(page_title="daytrade-lab", layout="wide")
st.title("daytrade-lab")
st.caption("Research + paper trading only. Nothing here trades real money, and nothing here is investment advice.")

page = st.sidebar.radio("View", ["5-year intraday re-test", "Round 2 ideas", "Research results", "Paper trading"])


def pct(x):
    return f"{x:+.2%}" if pd.notna(x) else "–"


if page == "5-year intraday re-test":
    L = REPORTS / "long"
    if not (L / "portfolio.csv").exists():
        st.warning("Run `python scripts/long_retest.py` first.")
        st.stop()
    port = pd.read_csv(L / "portfolio.csv")
    st.subheader("Intraday strategies on ~5 years of 5-minute bars (Alpaca IEX) · walk-forward out-of-sample")
    st.caption("Equal-weight across 8 symbols. Settings chosen on the previous 252 days, frozen for the next 63. Net of costs.")
    st.dataframe(port.style.format({"cagr": "{:+.1%}", "total": "{:+.1%}", "sharpe": "{:.2f}", "t_stat": "{:.2f}",
                                    "max_dd": "{:+.1%}"}), hide_index=True, use_container_width=True)
    cost = st.sidebar.selectbox("Cost model", ["base", "stressed"], key="c3")
    fig = go.Figure()
    for k in ["buy_hold", "orb", "orb_filtered", "momentum"]:
        f = L / f"portfolio_{k}_{'base' if k == 'buy_hold' else cost}.csv"
        if f.exists():
            e = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
            fig.add_scatter(x=e.index, y=e.values, name=k, line=dict(color=PALETTE.get(k, "#2e9e6a" if k == "momentum" else "#c2410c"),
                                                                       dash="dot" if k == "buy_hold" else None))
    fig.update_layout(height=380, yaxis_title="growth of $1", margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)
    if (L / "yearly.csv").exists():
        st.markdown("**Return by calendar year**")
        y = pd.read_csv(L / "yearly.csv")
        st.dataframe(y.style.format({c: "{:+.1%}" for c in y.columns if c not in ("strategy", "costs")}, na_rep="–"),
                     hide_index=True, use_container_width=True)
    summ = pd.read_csv(L / "summary.csv")
    with st.expander("Per symbol"):
        st.dataframe(summ[summ.costs == cost].style.format({"cagr": "{:+.1%}", "total": "{:+.1%}", "sharpe": "{:.2f}",
                     "t_stat": "{:.2f}", "max_dd": "{:+.1%}", "win_rate": "{:.0%}", "costs_pct": "{:.1%}",
                     "gross_total": "{:+.1%}"}, na_rep="–"), hide_index=True, use_container_width=True)

elif page == "Round 2 ideas":
    f = REPORTS / "ideas.csv"
    if not f.exists():
        st.warning("Run `python scripts/research_ideas.py` first.")
        st.stop()
    ideas = pd.read_csv(f)
    cost = st.sidebar.selectbox("Cost model", ["base", "stressed"], key="c2")
    st.subheader("Seven new ideas vs buy & hold · net of costs")
    st.caption("Multi-day ideas: daily bars Jan 2006 - Nov 2026, fixed textbook settings. "
               "Intraday ideas: 1h bars, walk-forward, ~1.9 years out-of-sample.")
    t = ideas[ideas.costs == cost][["idea", "horizon", "cagr", "sharpe", "max_dd", "turnover_yr", "cost_yr",
                                     "cagr_2006-15", "cagr_2016-26", "psr"]]
    st.dataframe(t.style.format({"cagr": "{:+.1%}", "sharpe": "{:.2f}", "max_dd": "{:+.1%}", "turnover_yr": "{:.1f}",
                                 "cost_yr": "{:.2%}", "cagr_2006-15": "{:+.1%}", "cagr_2016-26": "{:+.1%}",
                                 "psr": "{:.4f}"}, na_rep="–"), hide_index=True, use_container_width=True)
    rets = pd.read_csv(REPORTS / "ideas_daily_returns.csv", index_col=0, parse_dates=True)
    daily_cols = [c for c in rets.columns if "(1h" not in c]
    pick = st.multiselect("Growth of $1 (multi-day ideas, base costs, log scale)", daily_cols,
                          default=["SPY buy & hold", "60/40 SPY/IEF", "Trend: SPY > 200d SMA", "GTAA-5 trend (multi-asset)"])
    fig = go.Figure()
    for c in pick:
        g = (1 + rets[c].dropna()).cumprod()
        fig.add_scatter(x=g.index, y=g.values, name=c, line=dict(dash="dot" if "buy & hold" in c else None))
    fig.update_layout(height=420, yaxis_type="log", margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)
    fig = go.Figure()
    for c in pick:
        g = (1 + rets[c].dropna()).cumprod()
        fig.add_scatter(x=g.index, y=(g / g.cummax() - 1).values, name=c)
    fig.update_layout(height=260, yaxis_tickformat=".0%", yaxis_title="drawdown", margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)
    st.info("Best new idea by return: the 200-day trend filter (+8.1%/yr) - still below buy & hold (+10.7%/yr), "
            "but with less than half the worst drawdown. Nothing intraday was meaningfully profitable. "
            "Not investment advice.")

elif page == "Research results":
    if not (REPORTS / "summary.csv").exists():
        st.warning("No results yet - run `python scripts/run_research.py`.")
        st.stop()
    summ = pd.read_csv(REPORTS / "summary.csv")
    port = pd.read_csv(REPORTS / "portfolio.csv")
    c1, c2 = st.sidebar.columns(2)
    iv = st.sidebar.selectbox("Bar size", sorted(summ["interval"].unique()), index=0)
    cost = st.sidebar.selectbox("Cost model", ["base", "stressed"])

    st.subheader(f"Equal-weight portfolio across symbols · {iv} · out-of-sample · base costs")
    p = port[port.interval == iv].copy()
    st.dataframe(p[["strategy", "days", "net_return", "sharpe", "t_stat", "max_drawdown"]].style.format(
        {"net_return": "{:+.1%}", "sharpe": "{:.2f}", "t_stat": "{:.2f}", "max_drawdown": "{:+.1%}"}),
        hide_index=True, use_container_width=True)
    fig = go.Figure()
    for k in p.strategy:
        f = REPORTS / "equity" / f"portfolio_{iv}_{k}.csv"
        if f.exists():
            e = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
            fig.add_scatter(x=e.index, y=e.values, name=k, line=dict(color=PALETTE.get(k), width=2.5 if k == "buy_hold" else 1.6,
                                                                       dash="dot" if k == "buy_hold" else None))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="growth of $1", legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Per symbol")
    sym = st.selectbox("Symbol", sorted(summ.symbol.unique()))
    fig = go.Figure()
    for k in ["buy_hold", "orb", "vwap_mr", "momentum", "ml_gbm"]:
        f = REPORTS / "equity" / f"{iv}_{sym}_{k}.csv"
        if f.exists():
            e = pd.read_csv(f, index_col=0).iloc[:, 0]
            e.index = pd.to_datetime(e.index, utc=True).tz_convert("America/New_York")
            e = e.groupby(e.index.date).last()
            fig.add_scatter(x=list(e.index), y=e.values, name=k, line=dict(color=PALETTE.get(k)))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="equity ($)", legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)

    show = summ[(summ.interval == iv) & (summ.costs == cost)].copy()
    fmt = {c: "{:+.2%}" for c in ["net_return", "gross_return", "ann_return", "max_drawdown", "costs_pct"]}
    fmt |= {"sharpe": "{:.2f}", "t_stat": "{:.2f}", "win_rate": "{:.1%}", "turnover_per_day": "{:.2f}",
            "exposure": "{:.1%}", "avg_trade_bps": "{:.1f}", "profit_factor": "{:.2f}", "costs_paid": "${:,.0f}"}
    cols = ["symbol", "strategy", "days", "net_return", "gross_return", "sharpe", "t_stat", "max_drawdown", "trades",
            "win_rate", "avg_trade_bps", "turnover_per_day", "exposure", "costs_pct", "params"]
    st.dataframe(show[cols].style.format(fmt, na_rep="–"), use_container_width=True, hide_index=True)

    if (REPORTS / "in_sample_best.csv").exists():
        with st.expander("In-sample (cherry-picked) vs walk-forward out-of-sample Sharpe"):
            ins = pd.read_csv(REPORTS / "in_sample_best.csv")
            oos = summ[(summ.costs == "base")][["symbol", "interval", "strategy", "sharpe"]].rename(columns={"sharpe": "oos_sharpe"})
            st.dataframe(ins.merge(oos, on=["symbol", "interval", "strategy"]).query("interval == @iv"), hide_index=True,
                         use_container_width=True)

    if (REPORTS / "trades.csv").exists():
        with st.expander("Trades (out-of-sample, base costs)"):
            tr = pd.read_csv(REPORTS / "trades.csv")
            tr = tr[(tr.interval == iv) & (tr.symbol == sym)]
            st.dataframe(tr, hide_index=True, use_container_width=True)

else:
    if not DB.exists():
        st.info("No paper-trading runs yet. Try `python scripts/paper_trade.py --strategy orb --replay-days 5`.")
        st.stop()
    con = sqlite3.connect(DB)
    runs = pd.read_sql("select * from runs order by id desc", con)
    label = {r.id: f"#{r.id} · {r.mode} · {r.broker} · {r.strategy} · {r.symbol} {r.interval} · {r.started[:16]}" for r in runs.itertuples()}
    rid = st.sidebar.selectbox("Run", runs.id, format_func=label.get)

    k1, k2 = st.sidebar.columns(2)
    if KILL.exists():
        st.sidebar.error("KILL switch is ON")
        if st.sidebar.button("Re-arm (remove KILL file)"):
            KILL.unlink(missing_ok=True)
            st.rerun()
    else:
        st.sidebar.success("Kill switch armed (off)")
        if st.sidebar.button("Trigger kill switch", type="primary"):
            KILL.parent.mkdir(exist_ok=True)
            KILL.write_text(pd.Timestamp.now().isoformat())
            st.rerun()

    @st.fragment(run_every=15)
    def live_view():
        con = sqlite3.connect(DB)   # one connection per refresh (fragments run in other threads)
        bars = pd.read_sql("select * from bars where run_id=?", con, params=(int(rid),))
        orders = pd.read_sql("select * from orders where run_id=?", con, params=(int(rid),))
        events = pd.read_sql("select * from events where run_id=?", con, params=(int(rid),))
        if bars.empty:
            st.info("Waiting for the first completed bar…")
            return
        bars["ts"] = pd.to_datetime(bars.ts, utc=True).dt.tz_convert("America/New_York")
        start = bars.equity.iloc[0]
        bars["day"] = bars.ts.dt.date
        last = bars.iloc[-1]
        day0 = bars[bars.day == last.day].equity.iloc[0]
        filled = orders[orders.status.str.contains("fill", case=False, na=False)]
        c = st.columns(5)
        c[0].metric("Equity", f"${last.equity:,.0f}")
        c[1].metric("Total P&L", f"${last.equity - start:+,.0f}", pct(last.equity / start - 1), delta_color="off")
        c[2].metric("Today P&L", f"${last.equity - day0:+,.0f}", pct(last.equity / day0 - 1), delta_color="off")
        c[3].metric("Position", f"{int(last.position)} sh")
        c[4].metric("Orders / fills", f"{len(orders)} / {len(filled)}")
        fig = go.Figure()
        fig.add_scatter(x=bars.ts, y=bars.equity, name="equity", line=dict(color="#2f6fdf"))
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="equity ($)",
                          xaxis=dict(rangebreaks=[dict(bounds=["sat", "mon"]), dict(bounds=[16, 9.5], pattern="hour")]))
        st.plotly_chart(fig, use_container_width=True)
        fig = go.Figure()
        fig.add_scatter(x=bars.ts, y=bars.close, name="close", line=dict(color="#8a8f98"))
        if not filled.empty:
            f = filled.copy()
            f["ts"] = pd.to_datetime(f.ts, utc=True).dt.tz_convert("America/New_York")
            for side, color, sym in [(1, "#2e9e6a", "triangle-up"), (-1, "#d64545", "triangle-down")]:
                g = f[(f.qty > 0) == (side > 0)]
                fig.add_scatter(x=g.ts, y=g.price, mode="markers", name="buy" if side > 0 else "sell",
                                marker=dict(color=color, symbol=sym, size=10))
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="price",
                          xaxis=dict(rangebreaks=[dict(bounds=["sat", "mon"]), dict(bounds=[16, 9.5], pattern="hour")]))
        st.plotly_chart(fig, use_container_width=True)
        a, b = st.columns([3, 2])
        a.markdown("**Orders**")
        a.dataframe(orders.drop(columns=["run_id"]).iloc[::-1], hide_index=True, use_container_width=True)
        b.markdown("**Risk events / errors**")
        b.dataframe(events.drop(columns=["run_id"]).iloc[::-1], hide_index=True, use_container_width=True)

    live_view()
