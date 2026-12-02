"""Look and chart helpers for dashboard.py. Presentation only: nothing here computes a result.

Buy & hold always gets the darkest, heaviest mark, so it is never the line you overlook.
Series colours were checked with a colour-blindness validator on both surfaces; they belong to a
strategy, not to its rank, and never mean good or bad. Gains and losses carry a sign and an arrow.
"""
from __future__ import annotations

from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

NAMES = {"buy_hold": "Buy & hold", "orb": "Opening-range breakout", "orb_filtered": "Breakout + filter",
         "vwap_mr": "VWAP mean reversion", "momentum": "Intraday momentum", "ml_gbm": "ML signal"}
_BLUE, _ORANGE, _AQUA = ("#2a78d6", "#3987e5"), ("#eb6834", "#d95926"), ("#1baf7a", "#199e70")
_YELLOW, _MAGENTA, _GREEN = ("#eda100", "#c98500"), ("#e87ba4", "#d55181"), ("#008300", "#0ca30c")
_VIOLET = ("#6250d6", "#9085e9")
SERIES = {"orb": _BLUE, "orb_filtered": _ORANGE, "vwap_mr": _YELLOW, "momentum": _AQUA, "ml_gbm": _VIOLET,
          "60/40 SPY/IEF": _BLUE, "Trend: SPY > 200d SMA": _ORANGE, "RSI(2) mean reversion": _AQUA,
          "Dual momentum SPY/EFA/IEF": _YELLOW, "GTAA-5 trend (multi-asset)": _MAGENTA,
          "Overnight only (SPY)": _GREEN}
# Second channel besides hue, for lines that can cross.
DASH = {"ml_gbm": "dash", "orb_filtered": "dash", "Trend: SPY > 200d SMA": "dash",
        "GTAA-5 trend (multi-asset)": "dash", "Overnight only (SPY)": "dash"}
BENCHMARKS = {"buy_hold", "SPY buy & hold"}

LIGHT = dict(bg="#f5f9f6", band="#e6f1ea", ink="#14302a", muted="#50655d", line="#c3d6cb", grid="#dbe7e0",
             accent="#0b6b4f", loss="#a8323a", hole="#d3e2d9", on_kill="#ffffff")
DARK = dict(bg="#13251f", band="#1b3129", ink="#e8f2ec", muted="#a3b8ae", line="#34503f", grid="#24392f",
            accent="#6fcfa4", loss="#ff9a94", hole="#0c1915", on_kill="#13251f")
FONT = "Archivo, Helvetica Neue, Arial, sans-serif"


def is_dark() -> bool:
    return st.context.theme.type == "dark"


def tokens() -> dict:
    return DARK if is_dark() else LIGHT


def color(key: str) -> str:
    if key in BENCHMARKS:
        return tokens()["ink"]
    return SERIES[key][is_dark()] if key in SERIES else tokens()["muted"]


def name(key: str) -> str:
    return NAMES.get(key, key)


def inject_css() -> None:
    t = tokens()
    st.markdown("<style>:root{" + "".join(f"--dl-{k}:{v};" for k, v in t.items()) + "}" + CSS + "</style>",
                unsafe_allow_html=True)


CSS = """
.stMainBlockContainer{max-width:1180px;padding-top:3.6rem;padding-left:4.5rem;padding-right:3rem}
/* the tractor-feed edge of a ledger printout */
.stMain::before{content:"";position:absolute;left:18px;top:0;bottom:0;width:14px;pointer-events:none;
  background:radial-gradient(circle at 7px 13px,var(--dl-hole) 5px,transparent 5.6px) 0 0/14px 26px repeat-y}
.stMain{position:relative}
.dl-mast{display:flex;flex-wrap:wrap;gap:.4rem 2rem;align-items:baseline;border-bottom:3px solid var(--dl-ink);
  padding-bottom:.7rem}
.dl-mast h1{font-size:2.1rem;font-weight:700;letter-spacing:-.01em;margin:0;padding:0;line-height:1.1}
.dl-mast p{margin:0;font-size:1rem;font-weight:600;color:var(--dl-ink);max-width:62ch}
.dl-verdict{font-family:"Zilla Slab",Rockwell,Georgia,serif;font-size:clamp(1.55rem,3.4vw,2.3rem);font-weight:600;
  line-height:1.18;letter-spacing:-.01em;max-width:30ch;margin:1.4rem 0 .5rem;color:var(--dl-ink);text-wrap:balance}
.dl-lede{max-width:72ch;color:var(--dl-muted);font-size:1rem;line-height:1.5;margin:0 0 .8rem}
.dl-note{border-left:4px solid var(--dl-ink);background:var(--dl-band);padding:.75rem 1rem;max-width:78ch;
  line-height:1.5;margin:.6rem 0 1.2rem;color:var(--dl-ink)}
.dl-h{font-family:"Zilla Slab",Rockwell,Georgia,serif;font-size:1.3rem;font-weight:600;margin:1.6rem 0 .3rem;
  color:var(--dl-ink);line-height:1.25}
.dl-wrap{overflow-x:auto;margin:.3rem 0 1rem;border-bottom:1px solid var(--dl-line)}
.dl-wrap:focus-visible{outline:2px solid var(--dl-accent);outline-offset:2px}
table.dl{border-collapse:collapse;width:100%;font-size:.92rem;font-variant-numeric:tabular-nums;color:var(--dl-ink);
  margin:0}
table.dl th,table.dl td{padding:.5rem .55rem;text-align:right;border:0;white-space:nowrap}
table.dl th{font-weight:600;color:var(--dl-muted);border-bottom:1px solid var(--dl-line);vertical-align:bottom}
table.dl th:first-child,table.dl td:first-child,table.dl .txt{text-align:left}
table.dl td.txt{white-space:normal;min-width:7.5rem}
table.dl th{white-space:normal;line-height:1.2}
table.dl tbody tr:nth-child(odd){background:var(--dl-band)}
table.dl tr.bench td{font-weight:700}
table.dl tr.bench td:first-child{box-shadow:inset 5px 0 0 var(--dl-ink);padding-left:1rem}
.dl-up{color:var(--dl-accent)}.dl-dn{color:var(--dl-loss)}
ul.dl-gap{list-style:none;margin:.3rem 0 .6rem;padding:0}
ul.dl-gap li{display:grid;grid-template-columns:15rem 6rem 1fr;gap:0 1rem;align-items:center;padding:.4rem 0;margin:0;
  border-bottom:1px solid var(--dl-grid);font-variant-numeric:tabular-nums;color:var(--dl-ink)}
ul.dl-gap li.bench{font-weight:700}
ul.dl-gap .val{text-align:right;white-space:nowrap}
ul.dl-gap .trk{position:relative;height:20px;display:block}
ul.dl-gap .trk i{position:absolute;top:0;bottom:0;min-width:2px}
ul.dl-gap .trk b{position:absolute;top:-.4rem;bottom:-.4rem;width:1px;background:var(--dl-ink)}
.dl-fig{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));border-top:1px solid var(--dl-line);
  border-bottom:1px solid var(--dl-line);margin:.6rem 0 1.2rem}
.dl-fig div{padding:.75rem 1rem .75rem 0}
.dl-fig dt{font-size:.9rem;color:var(--dl-muted)}
.dl-fig dd{margin:.1rem 0 0;font-size:1.45rem;font-weight:600;color:var(--dl-ink);line-height:1.2}
.dl-fig dd small{display:block;font-size:.9rem;font-weight:500}
dl.dl-fig{margin:.6rem 0 1.2rem}
.dl-kill{border:2px solid var(--dl-loss);padding:.6rem .9rem;font-weight:700;color:var(--dl-loss)}
.dl-kill,.dl-ready{margin-bottom:.5rem}
.dl-ready{border:1px solid var(--dl-line);padding:.6rem .9rem;font-weight:600;color:var(--dl-ink)}
.st-key-nav [role=radiogroup]{gap:0 1.6rem;border-bottom:1px solid var(--dl-line);flex-wrap:wrap}
.st-key-nav [role=radiogroup] label{padding:.55rem 0;margin:0;border-bottom:3px solid transparent}
.st-key-nav [role=radiogroup] label>div>div:first-child:not(:last-child){display:none}
.st-key-nav [role=radiogroup] label:has(input:checked){border-bottom-color:var(--dl-ink)}
.st-key-nav [role=radiogroup] label:has(input:checked) p{font-weight:700}
.st-key-nav [role=radiogroup] label:has(input:focus-visible){outline:2px solid var(--dl-accent);outline-offset:2px}
.stMultiSelect [data-tag]{background:var(--dl-ink);color:var(--dl-bg)}
.stMultiSelect [data-tag] *{color:var(--dl-bg)}
.st-key-kill_on button{background:var(--dl-loss);border-color:var(--dl-loss);color:var(--dl-on_kill)}
.st-key-kill_on button p{font-weight:700}
@media (max-width:700px){
  .stMainBlockContainer{padding-left:1rem;padding-right:1rem}
  .stMain::before{display:none}
  .dl-mast h1{font-size:1.7rem}
  ul.dl-gap li{grid-template-columns:1fr auto;gap:.3rem .8rem}
  ul.dl-gap .trk{grid-column:1/-1;height:14px}
  table.dl th,table.dl td{padding:.45rem .55rem}
}
"""


# ---------------------------------------------------------------- text blocks
def html(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


def masthead() -> None:
    html("<div class='dl-mast'><h1>Daytrade Lab</h1><p>Research and paper trading only. Nothing here trades real "
         "money, and nothing here is investment advice.</p></div>")


def verdict(text: str, lede: str = "") -> None:
    html(f"<div class='dl-verdict' role='heading' aria-level='2'>{escape(text.replace('buy & hold', 'buy\u00a0&\u00a0hold'))}</div>"
         + (f"<p class='dl-lede'>{escape(lede)}</p>" if lede else ""))


def heading(text: str) -> None:
    html(f"<div class='dl-h' role='heading' aria-level='3'>{escape(text)}</div>")


def note(text: str) -> None:
    html(f"<div class='dl-note'>{escape(text)}</div>")


def signed(x, fmt: str = "+.1%") -> str:
    """'▲ +1.2%' or '▼ −1.2%': sign and arrow first, colour only as a third cue."""
    if pd.isna(x):
        return "–"
    if fmt == "+.1%" and 0 < abs(x) < 0.001:
        fmt = "+.2%"          # a small loss must not round to "−0.0%"
    s = format(x, fmt).replace("-", "−")
    if not any(ch in "123456789" for ch in s):
        return s
    return f"<span class='dl-up'>▲ {s}</span>" if x > 0 else f"<span class='dl-dn'>▼ {s}</span>"


def plain(fmt: str):
    return lambda x: "–" if pd.isna(x) else format(x, fmt).replace("-", "−")


def text(x) -> str:
    return "–" if pd.isna(x) else escape(str(x))


def table(df: pd.DataFrame, cols: list[tuple], bench_col: str | None = None) -> None:
    """cols: (column, header, formatter, is_text). Rows whose bench_col is a benchmark are marked."""
    head = "".join(f"<th scope='col'{' class=txt' if tx else ''}>{escape(h)}</th>" for _, h, _, tx in cols)
    body = ""
    for _, r in df.iterrows():
        cls = " class='bench'" if bench_col and r[bench_col] in BENCHMARKS else ""
        body += f"<tr{cls}>" + "".join(f"<td{' class=txt' if tx else ''}>{f(r[c])}</td>" for c, _, f, tx in cols) + "</tr>"
    html(f"<div class='dl-wrap' tabindex='0' role='region' aria-label='Results table'><table class='dl'><thead><tr>{head}"
         f"</tr></thead><tbody>{body}</tbody></table></div>")


def figures(items: list[tuple[str, str, str]]) -> None:
    html("<dl class='dl-fig'>" + "".join(
        f"<div><dt>{escape(k)}</dt><dd>{v}{f'<small>{s}</small>' if s else ''}</dd></div>" for k, v, s in items) + "</dl>")


# ---------------------------------------------------------------- charts
def _layout(fig: go.Figure, height: int, ytitle: str = "", legend: bool = True) -> None:
    t = tokens()
    ax = dict(gridcolor=t["grid"], linecolor=t["line"], zeroline=False, tickfont=dict(color=t["muted"], size=12),
              title_font=dict(color=t["muted"], size=12), automargin=True)
    fig.update_layout(height=height, margin=dict(l=4, r=8, t=8, b=4), paper_bgcolor=t["bg"], plot_bgcolor=t["bg"],
                      font=dict(family=FONT, color=t["ink"], size=13), showlegend=legend, hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=t["ink"], size=12)),
                      hoverlabel=dict(bgcolor=t["band"], bordercolor=t["line"], font=dict(family=FONT, color=t["ink"])))
    fig.update_xaxes(**ax, showgrid=False)
    fig.update_yaxes(**ax, title=ytitle)


def show(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, theme=None, width="stretch", key=key, config={"displayModeBar": False})


def lines(series: dict[str, pd.Series], key: str, height: int = 380, log: bool = False,
          fmt: str = ".2f", pct: bool = False, baseline: float | None = None, end_value: bool = True) -> None:
    """Line chart. The legend carries each line's final value, so nothing depends on matching colours."""
    t = tokens()
    fig = go.Figure()
    for k, s in series.items():
        bench = k in BENCHMARKS
        end = f"{s.iloc[-1]:{'.1%' if pct else fmt}}".replace("-", "−")
        fig.add_scatter(x=s.index, y=s.values, name=f"{name(k)}  {end}" if end_value else name(k), mode="lines",
                        line=dict(color=color(k), width=3 if bench else 2, dash=None if bench else DASH.get(k)),
                        hovertemplate="%{y:" + (".1%" if pct else fmt) + "}")
    _layout(fig, height)
    if baseline is not None:
        fig.add_hline(y=baseline, line=dict(color=t["muted"], width=1))
    if log:
        fig.update_yaxes(type="log", tickvals=[0.25, 0.5, 1, 2, 4, 8, 16], ticktext=["0.25", "0.5", "1", "2", "4", "8", "16"])
    if pct:
        fig.update_yaxes(tickformat=".0%")
    show(fig, key)


def gap_bars(rows: list[tuple[str, str, float]], caption: str) -> None:
    """Every result from one shared zero line, every value printed, nothing left out or rescaled.
    rows: (key, label, value). HTML rather than a plot so the labels never collide on a phone."""
    vals = [r[2] for r in rows]
    lo, hi = min(vals + [0]), max(vals + [0])
    span = (hi - lo) or 1
    zero = -lo / span * 100
    out = ""
    for key, label, v in sorted(rows, key=lambda r: -r[2]):
        left, width = (zero, v / span * 100) if v >= 0 else (zero + v / span * 100, -v / span * 100)
        cls = " bench" if key in BENCHMARKS else ""
        radius = "0 4px 4px 0" if v >= 0 else "4px 0 0 4px"
        out += (f"<li class='{cls.strip()}' title='{escape(label)}: {v:+.2%}'><span class='lab'>{escape(label)}</span>"
                f"<span class='val'>{signed(v)}</span><span class='trk'><i style='left:{left:.2f}%;width:{width:.2f}%;"
                f"background:{color(key)};border-radius:{radius}'></i><b style='left:{zero:.2f}%'></b></span></li>")
    html(f"<ul class='dl-gap'>{out}</ul><p class='dl-lede'>{escape(caption)}</p>")
