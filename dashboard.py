"""Streamlit dashboard: research results + paper-trading monitor.

    .venv/bin/streamlit run dashboard.py

Look and chart helpers live in dash_style.py, the theme in .streamlit/config.toml.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")  # avoid thread oversubscription (sklearn/BLAS)

import sqlite3
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import dash_style as ui

ROOT = Path(__file__).resolve().parent
REPORTS, DB, KILL = ROOT / "reports", ROOT / "state" / "paper.db", ROOT / "state" / "KILL"
COUNT = ["None", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]

st.set_page_config(page_title="Daytrade Lab", layout="wide")
ui.inject_css()
ui.masthead()

page = st.radio("Page", ["5-year intraday re-test", "Round 2 ideas", "Research results", "Paper trading"],
                horizontal=True, label_visibility="collapsed", key="nav")


def verdict_line(values: pd.Series, bench: float, noun: str) -> str:
    """One plain sentence, always computed from the results on screen."""
    n, beat, lost = len(values), int((values > bench).sum()), int((values < 0).sum())
    first = (f"None of the {n} {noun} beat buy & hold" if beat == 0 else
             f"{COUNT[beat]} of {n} {noun} {'ended' if bench < 0 else 'came out'} ahead of buy & hold")
    second = (f"all {n} lost money" if lost == n else "none lost money" if lost == 0 else f"{lost} of {n} lost money")
    return f"{first}, and {second}." if beat == 0 else f"{first}, but {second}."


if page == "5-year intraday re-test":
    L = REPORTS / "long"
    if not (L / "portfolio.csv").exists():
        st.warning("Run `python scripts/long_retest.py` first.")
        st.stop()
    port = pd.read_csv(L / "portfolio.csv")
    cost = st.segmented_control("Cost model", ["base", "stressed"], default="base", key="c3") or "base"
    chosen = port[(port.costs == cost) & (port.strategy != "buy_hold")]
    bench = port[port.strategy == "buy_hold"].iloc[0]

    ui.verdict(verdict_line(chosen.cagr, bench.cagr, "day-trading strategies"),
               "Intraday strategies on about 5 years of 5-minute bars (Alpaca IEX), walk-forward out-of-sample, "
               f"net of {cost} costs. Equal weight across 8 symbols. Settings chosen on the previous 252 days, "
               "frozen for the next 63.")
    ui.note("Seven of the eight symbols end on 27–28 Oct 2026, so the portfolio's last 21 days are AMZN alone. "
            "Stopping at 27 Oct changes little, and no strategy becomes profitable.")
    ui.heading("Return per year, against buy & hold")
    ui.gap_bars([(r.strategy, ui.name(r.strategy), r.cagr) for r in pd.concat([chosen, bench.to_frame().T]).itertuples()],
                f"Return per year, net of {cost} costs. The vertical line is zero.")
    if cost == "stressed":
        ui.note("Buy & hold is shown at base costs. It trades once, so no stressed version was run.")

    ui.heading("Growth of $1")
    curves = {}
    for k in ["buy_hold", "orb", "orb_filtered", "momentum"]:
        f = L / f"portfolio_{k}_{'base' if k == 'buy_hold' else cost}.csv"
        if f.exists():
            curves[k] = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
    ui.lines(curves, "long_growth", baseline=1)

    ui.heading("Every result, base and stressed costs")
    ui.table(port, [("strategy", "Strategy", lambda k: ui.text(ui.name(k)), True), ("costs", "Costs", ui.text, True),
                    ("days", "Days", ui.plain(",.0f"), False), ("cagr", "Return / yr", ui.signed, False),
                    ("total", "Total return", ui.signed, False), ("sharpe", "Sharpe", ui.plain(".2f"), False),
                    ("t_stat", "t-stat", ui.plain(".2f"), False), ("max_dd", "Max drawdown", ui.plain("+.1%"), False)],
             bench_col="strategy")
    if (L / "yearly.csv").exists():
        ui.heading("Return by calendar year")
        y = pd.read_csv(L / "yearly.csv")
        ui.table(y, [("strategy", "Strategy", lambda k: ui.text(ui.name(k)), True), ("costs", "Costs", ui.text, True)]
                 + [(c, c, ui.signed, False) for c in y.columns if c not in ("strategy", "costs")], bench_col="strategy")
    summ = pd.read_csv(L / "summary.csv")
    with st.expander("Per symbol"):
        st.dataframe(summ[summ.costs == cost].style.format({"cagr": "{:+.1%}", "total": "{:+.1%}", "sharpe": "{:.2f}",
                     "t_stat": "{:.2f}", "max_dd": "{:+.1%}", "win_rate": "{:.0%}", "costs_pct": "{:.1%}",
                     "gross_total": "{:+.1%}"}, na_rep="–"), hide_index=True, width="stretch")

elif page == "Round 2 ideas":
    f = REPORTS / "ideas.csv"
    if not f.exists():
        st.warning("Run `python scripts/research_ideas.py` first.")
        st.stop()
    ideas = pd.read_csv(f)
    cost = st.segmented_control("Cost model", ["base", "stressed"], default="base", key="c2") or "base"
    t = ideas[ideas.costs == cost]
    spy = t[t.idea == "SPY buy & hold"].iloc[0]
    new = t[t.kind == "idea"]
    ui.verdict(verdict_line(new.cagr, spy.cagr, "new ideas"),
               "Multi-day ideas: daily bars Jan 2006 to Nov 2026, fixed textbook settings. Intraday ideas: 1h bars, "
               f"walk-forward, about 1.9 years out-of-sample, so their window is not the same. Net of {cost} costs.")
    base_t = ideas[ideas.costs == "base"].set_index("idea")
    trend, spy0 = base_t.loc["Trend: SPY > 200d SMA"], base_t.loc["SPY buy & hold"]
    ui.note(f"Best new idea by return: the 200-day trend filter ({trend.cagr:+.1%}/yr at base costs), still below buy & "
            f"hold ({spy0.cagr:+.1%}/yr), but with less than half the worst drawdown ({trend.max_dd:.1%} against "
            f"{spy0.max_dd:.1%}). Nothing intraday was meaningfully profitable. Not investment advice.".replace("-", "−")
            .replace("200−day", "200-day"))
    ui.heading("Return per year, against buy & hold")
    ui.gap_bars([(r.idea, r.idea, r.cagr) for r in t.itertuples()],
                f"Return per year, net of {cost} costs. The vertical line is zero. The two 1h ideas cover about 1.9 years.")

    ui.heading("Every idea")
    ui.table(t, [("idea", "Idea", ui.text, True), ("horizon", "Horizon", ui.text, True),
                 ("cagr", "Return / yr", ui.signed, False), ("sharpe", "Sharpe", ui.plain(".2f"), False),
                 ("max_dd", "Max drawdown", ui.plain("+.1%"), False), ("turnover_yr", "Turnover / yr", ui.plain(".1f"), False),
                 ("cost_yr", "Costs / yr", ui.plain(".2%"), False), ("cagr_2006-15", "2006–15 / yr", ui.signed, False),
                 ("cagr_2016-26", "2016–26 / yr", ui.signed, False), ("psr", "P(Sharpe > 0)", ui.plain(".4f"), False)],
             bench_col="idea")

    rets = pd.read_csv(REPORTS / "ideas_daily_returns.csv", index_col=0, parse_dates=True)
    daily_cols = [c for c in rets.columns if "(1h" not in c]
    ui.heading("Growth of $1: multi-day ideas, base costs, log scale")
    pick = st.multiselect("Ideas on the charts", daily_cols,
                          default=["SPY buy & hold", "60/40 SPY/IEF", "Trend: SPY > 200d SMA", "GTAA-5 trend (multi-asset)"])
    if pick:
        growth = {c: (1 + rets[c].dropna()).cumprod() for c in pick}
        ui.lines(growth, "ideas_growth", height=440, log=True)
        ui.heading("Drawdown from the previous peak")
        ui.lines({c: g / g.cummax() - 1 for c, g in growth.items()}, "ideas_dd", height=300, pct=True,
                 baseline=0, end_value=False)
    else:
        st.info("Pick at least one idea to draw its charts.")

elif page == "Research results":
    if not (REPORTS / "summary.csv").exists():
        st.warning("No results yet - run `python scripts/run_research.py`.")
        st.stop()
    summ = pd.read_csv(REPORTS / "summary.csv")
    port = pd.read_csv(REPORTS / "portfolio.csv")
    bars_opts = sorted(summ["interval"].unique())
    iv = st.segmented_control("Bar size", bars_opts, default=bars_opts[0], key="iv") or bars_opts[0]
    p = port[port.interval == iv].copy()
    strat, bench = p[p.strategy != "buy_hold"], p[p.strategy == "buy_hold"].iloc[0]
    ui.verdict(verdict_line(strat.net_return, bench.net_return, "strategies"),
               f"Equal-weight portfolio across symbols, {iv} bars, {int(p.days.max())} out-of-sample days, base costs.")
    if p.days.max() < 60:
        ui.note(f"Only {int(p.days.max())} trading days. That is far too short to judge a strategy, and buy & hold fell "
                f"{abs(bench.net_return):.1%} over it, so losing less than the market here is not an edge."
                if bench.net_return < 0 else
                f"Only {int(p.days.max())} trading days. That is far too short to judge a strategy.")
    ui.heading("Net return over the period, against buy & hold")
    ui.gap_bars([(r.strategy, ui.name(r.strategy), r.net_return) for r in p.itertuples()],
                "Net return over the whole period, base costs. The vertical line is zero.")
    ui.heading("Growth of $1")
    curves = {}
    for k in p.strategy:
        f = REPORTS / "equity" / f"portfolio_{iv}_{k}.csv"
        if f.exists():
            curves[k] = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
    ui.lines(curves, "r1_growth", baseline=1)
    ui.table(p, [("strategy", "Strategy", lambda k: ui.text(ui.name(k)), True), ("days", "Days", ui.plain(",.0f"), False),
                 ("net_return", "Net return", ui.signed, False), ("sharpe", "Sharpe", ui.plain(".2f"), False),
                 ("t_stat", "t-stat", ui.plain(".2f"), False), ("max_drawdown", "Max drawdown", ui.plain("+.1%"), False)],
             bench_col="strategy")

    ui.heading("Per symbol")
    a, b = st.columns(2)
    sym = a.selectbox("Symbol", sorted(summ.symbol.unique()))
    with b:
        cost = st.segmented_control("Cost model (table below)", ["base", "stressed"], default="base", key="c1") or "base"
    curves = {}
    for k in ["buy_hold", "orb", "vwap_mr", "momentum", "ml_gbm"]:
        f = REPORTS / "equity" / f"{iv}_{sym}_{k}.csv"
        if f.exists():
            e = pd.read_csv(f, index_col=0).iloc[:, 0]
            e.index = pd.to_datetime(e.index, utc=True).tz_convert("America/New_York")
            e = e.groupby(e.index.date).last()
            e.index = pd.to_datetime(e.index)
            curves[k] = e
    if curves:
        st.caption(f"{sym} equity, $100,000 start, base costs")
        ui.lines(curves, "r1_sym", height=340, fmt=",.0f", baseline=100_000)

    shown = summ[(summ.interval == iv) & (summ.costs == cost)].copy()
    fmt = {c: "{:+.2%}" for c in ["net_return", "gross_return", "ann_return", "max_drawdown", "costs_pct"]}
    fmt |= {"sharpe": "{:.2f}", "t_stat": "{:.2f}", "win_rate": "{:.1%}", "turnover_per_day": "{:.2f}",
            "exposure": "{:.1%}", "avg_trade_bps": "{:.1f}", "profit_factor": "{:.2f}", "costs_paid": "${:,.0f}"}
    cols = ["symbol", "strategy", "days", "net_return", "gross_return", "sharpe", "t_stat", "max_drawdown", "trades",
            "win_rate", "avg_trade_bps", "turnover_per_day", "exposure", "costs_pct", "params"]
    st.caption(f"Every symbol and strategy, {iv} bars, {cost} costs")
    st.dataframe(shown[cols].style.format(fmt, na_rep="–"), width="stretch", hide_index=True)

    if (REPORTS / "in_sample_best.csv").exists():
        with st.expander("In-sample (cherry-picked) vs walk-forward out-of-sample Sharpe"):
            ins = pd.read_csv(REPORTS / "in_sample_best.csv")
            oos = summ[(summ.costs == "base")][["symbol", "interval", "strategy", "sharpe"]].rename(columns={"sharpe": "oos_sharpe"})
            st.dataframe(ins.merge(oos, on=["symbol", "interval", "strategy"]).query("interval == @iv"), hide_index=True,
                         width="stretch")

    if (REPORTS / "trades.csv").exists():
        with st.expander("Trades (out-of-sample, base costs)"):
            tr = pd.read_csv(REPORTS / "trades.csv")
            tr = tr[(tr.interval == iv) & (tr.symbol == sym)]
            st.dataframe(tr, hide_index=True, width="stretch")

else:
    if not DB.exists():
        st.info("No paper-trading runs yet. Try `python scripts/paper_trade.py --strategy orb --replay-days 5`.")
        st.stop()
    con = sqlite3.connect(DB)
    runs = pd.read_sql("select * from runs order by id desc", con)
    label = {r.id: f"#{r.id} · {r.mode} · {r.broker} · {r.strategy} · {r.symbol} {r.interval} · {r.started[:16]}" for r in runs.itertuples()}
    left, right = st.columns([3, 2], vertical_alignment="bottom")
    rid = left.selectbox("Run", runs.id, format_func=label.get)
    run = runs[runs.id == rid].iloc[0]

    with right:
        if KILL.exists():
            ui.html("<div class='dl-kill' role='status'>■ Kill switch is ON</div>")
            if st.button("Re-arm (remove KILL file)", width="stretch"):
                KILL.unlink(missing_ok=True)
                st.rerun()
        else:
            ui.html("<div class='dl-ready' role='status'>● Kill switch armed (off)</div>")
            if st.button("Trigger kill switch", type="primary", width="stretch", key="kill_on"):
                KILL.parent.mkdir(exist_ok=True)
                KILL.write_text(pd.Timestamp.now().isoformat())
                st.rerun()

    if run.broker == "alpaca_paper":
        ui.note("Alpaca paper account. These are paper orders: no real money is involved.")
    elif run["mode"] == "live":
        ui.note("Live market bars with fills simulated on this Mac. No order was sent to Alpaca.")
    else:
        ui.note(f"{str(run['mode']).capitalize()} of past data with simulated fills. No order was sent to Alpaca, and a "
                "short simulated run says nothing about whether a strategy works.")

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

        def money(x):
            return f"{x:+,.0f}".replace("-", "−$").replace("+", "+$")

        ui.figures([("Equity", f"${last.equity:,.0f}", ""),
                    ("Total P&L", money(last.equity - start), ui.signed(last.equity / start - 1, "+.2%")),
                    ("Today P&L", money(last.equity - day0), ui.signed(last.equity / day0 - 1, "+.2%")),
                    ("Position", f"{int(last.position)} sh".replace("-", "−"), ""),
                    ("Orders / fills", f"{len(orders)} / {len(filled)}", "")])
        breaks = dict(rangebreaks=[dict(bounds=["sat", "mon"]), dict(bounds=[16, 9.5], pattern="hour")])
        t = ui.tokens()
        ui.heading("Equity ($)")
        fig = go.Figure()
        fig.add_scatter(x=bars.ts, y=bars.equity, name="Equity", line=dict(color=ui.color("orb"), width=2),
                        hovertemplate="$%{y:,.0f}")
        ui._layout(fig, 270, legend=False)
        fig.add_hline(y=start, line=dict(color=t["muted"], width=1))
        fig.update_xaxes(**breaks)
        ui.show(fig, "paper_equity")
        ui.heading(f"{run.symbol} price ($) and fills")
        fig = go.Figure()
        fig.add_scatter(x=bars.ts, y=bars.close, name="Close", line=dict(color=t["muted"], width=2),
                        hovertemplate="%{y:,.2f}")
        if not filled.empty:
            f = filled.copy()
            f["ts"] = pd.to_datetime(f.ts, utc=True).dt.tz_convert("America/New_York")
            for side, key, sym in [(1, "orb", "triangle-up"), (-1, "orb_filtered", "triangle-down")]:
                g = f[(f.qty > 0) == (side > 0)]
                fig.add_scatter(x=g.ts, y=g.price, mode="markers", name="Buy" if side > 0 else "Sell",
                                marker=dict(color=ui.color(key), symbol=sym, size=12, line=dict(color=t["bg"], width=2)),
                                hovertemplate="%{y:,.2f}")
        ui._layout(fig, 290)
        fig.update_xaxes(**breaks)
        ui.show(fig, "paper_price")
        a, b = st.columns([3, 2])
        with a:
            ui.heading("Orders")
            st.dataframe(orders.drop(columns=["run_id"]).iloc[::-1], hide_index=True, width="stretch")
        with b:
            ui.heading("Risk events and errors")
            st.dataframe(events.drop(columns=["run_id"]).iloc[::-1], hide_index=True, width="stretch")

    live_view()
