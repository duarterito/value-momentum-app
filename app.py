"""Value & Momentum: interactive backtest of the 50/50 VLUE/MTUM strategy.

Run locally with:  streamlit run app.py
All calculations live in strategy.py and match value_momentum_backtest.ipynb.
This file only draws the page.
"""

from __future__ import annotations

import base64
from functools import lru_cache
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

import charts
import strategy as s

GITHUB_URL = "https://github.com/duarterito/value-momentum-app"
APP_URL = "https://value-momentum-app.streamlit.app"
NOTEBOOK_NAME = "value_momentum_backtest.ipynb"
COURSE = "2270 Financial Modeling"
GROUP = "Group D"
ASSETS_DIR = Path(__file__).parent / "assets"
TEAM = [  # (name, student number, photo); alphabetical by first name
    ("Albert Sylvester", "80755", "albert_sylvester.jpg"),
    ("Alex Brodbeck", "82472", "alex_brodbeck.jpg"),
    ("Alexander Elgazar", "79070", "alexander_elgazar.jpg"),
    ("Derek Lesbats", "72502", "derek_lesbats.jpg"),
    ("Duarte Rito Mota Pinto", "79894", "duarte_rito_mota_pinto.jpg"),
    ("Joao Ferreira Gomes", "56544", "joao_ferreira_gomes.jpg"),
]

st.set_page_config(page_title="Value & Momentum · Nova SBE", layout="wide", initial_sidebar_state="collapsed")

PLOT_CONFIG = {"displayModeBar": False}
MONTH_ENDS = list(pd.date_range(s.EVALUATION_START, s.EVALUATION_END, freq="ME"))
MIN_MONTHS = 24
COST_MAX = 50
ESTIMATION_WINDOWS = [24, 36, 48, 60]
MOVING_AVERAGE_WINDOWS = [6, 8, 10, 12]
METHOD_LABELS = {s.FIXED: "Fixed", s.MAX_SHARPE: "Max Sharpe", s.MIN_VARIANCE: "Min variance"}
BASE = s.Settings()

PERCENT_ROWS = ["Annualized avg. return", "CAGR", "Cumulative return", "Annualized volatility",
                "Alpha (annualized)", "Tracking error", "Maximum drawdown"]
TABLE_ROWS = ["Annualized avg. return", "CAGR", "Annualized volatility", "Sharpe ratio",
              "Alpha (annualized)", "Alpha t-statistic", "Beta", "Tracking error",
              "Information ratio", "Maximum drawdown"]

# --- Style ------------------------------------------------------------------------
GLASS = """
    background: rgba(255, 255, 255, 0.62);
    backdrop-filter: blur(22px) saturate(180%);
    -webkit-backdrop-filter: blur(22px) saturate(180%);
    border: 1px solid rgba(255, 255, 255, 0.75);
    border-radius: 10px;
    box-shadow: 0 1px 2px rgba(15, 27, 45, 0.04), 0 12px 32px rgba(15, 27, 45, 0.07),
                inset 0 1px 0 rgba(255, 255, 255, 0.9);
"""
st.markdown(
    f"""
<style>
  .stApp {{
    background:
      radial-gradient(1200px 600px at 8% -10%, rgba(196, 214, 240, 0.75), transparent 60%),
      radial-gradient(900px 520px at 100% 0%, rgba(244, 226, 200, 0.55), transparent 60%),
      radial-gradient(900px 700px at 60% 110%, rgba(214, 226, 240, 0.6), transparent 60%),
      #EEF1F5;
  }}
  header[data-testid="stHeader"] {{ background: transparent; }}
  .block-container {{ padding: 2.25rem 2.5rem 3rem; max-width: 1760px; }}
  [data-testid="stMainBlockContainer"] > div > [data-testid="stHorizontalBlock"] {{ gap: 2rem; }}

  .st-key-panel, .st-key-chart {{ {GLASS} padding: 1.25rem 1.25rem 1.4rem; }}
  .st-key-chart {{ margin-top: 0.4rem; }}
  .st-key-panel {{ gap: 0.6rem; }}
  [data-testid="stMarkdownContainer"]:has(> div, > table) {{ margin-bottom: 0; }}
  .glass {{ {GLASS} padding: 1rem 1.15rem; }}

  /* type */
  h1 {{ font-weight: 800 !important; letter-spacing: -0.035em; color: #0F1B2D;
        font-size: 2.05rem !important; padding: 0.15rem 0 0.3rem !important; }}
  .overline {{ font-size: 0.66rem; letter-spacing: 0.14em; text-transform: uppercase; color: #6B7685; }}
  .lede {{ color: #4A5563; font-size: 0.85rem; max-width: 52rem; margin-bottom: 0.6rem; }}
  .note {{ color: #8A6416; font-size: 0.8rem; }}
  .label {{ font-size: 0.66rem; letter-spacing: 0.14em; text-transform: uppercase; color: #7A8492;
            font-weight: 600; padding-top: 0.4rem; }}
  .row {{ display: flex; justify-content: space-between; align-items: baseline; }}
  .row b {{ font-size: 0.92rem; color: #0F1B2D; font-weight: 700; }}
  .hint {{ font-size: 0.72rem; color: #7A8492; line-height: 1.4; }}
  .ends {{ display: flex; justify-content: space-between; font-size: 0.7rem; color: #8A94A2;
           margin-top: -0.75rem; }}

  /* brand and team */
  .brand {{ display: flex; align-items: center; gap: 0.75rem; padding-bottom: 0.35rem; }}
  .brand img {{ height: 30px; }}
  .brand div {{ font-size: 0.72rem; color: #5B6573; line-height: 1.3; border-left: 1px solid rgba(15,27,45,0.12);
                padding-left: 0.75rem; }}
  .team {{ display: flex; flex-direction: column; gap: 0.5rem; margin-top: 0.15rem; }}
  .member {{ display: flex; align-items: center; gap: 0.6rem; font-size: 0.78rem; color: #1E2A3A; }}
  .member img, .member .initials {{ width: 26px; height: 26px; border-radius: 50%; object-fit: cover;
                                    flex-shrink: 0; box-shadow: 0 0 0 2px rgba(255,255,255,0.9); }}
  .member .initials {{ display: flex; align-items: center; justify-content: center; background: #13243A;
                       color: #fff; font-size: 0.65rem; font-weight: 600; letter-spacing: 0.04em; }}
  .member span:last-child {{ margin-left: auto; color: #8A94A2; font-variant-numeric: tabular-nums;
                             font-size: 0.78rem; }}

  /* allocation split */
  .split {{ display: flex; height: 1.3rem; border-radius: 4px; overflow: hidden; font-size: 0.7rem;
            font-weight: 600; }}
  .split div {{ display: flex; align-items: center; justify-content: center; color: #fff;
                white-space: nowrap; overflow: hidden; transition: width 0.3s ease; }}

  /* hero and metric cards */
  .hero {{ display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap; gap: 1rem; }}
  .hero small {{ display: block; font-size: 0.7rem; color: #6B7685; }}
  .hero .big {{ font-size: 2.45rem; font-weight: 800; letter-spacing: -0.04em; color: #0F1B2D; line-height: 1.05; }}
  .hero .big span {{ font-size: 0.85rem; font-weight: 500; color: #6B7685; letter-spacing: 0; margin-left: 0.35rem; }}
  .hero .side {{ display: flex; gap: 2.75rem; }}
  .hero .side b {{ display: block; font-size: 1.2rem; font-weight: 700; color: #0F1B2D; letter-spacing: -0.02em; }}
  .grid {{ display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 1rem; margin: 1rem 0; }}
  .card small {{ font-size: 0.7rem; color: #6B7685; }}
  .card .value {{ font-size: 1.3rem; font-weight: 700; letter-spacing: -0.03em; color: #0F1B2D; margin: 0.15rem 0 0.35rem; }}
  .chip {{ display: inline-block; font-size: 0.64rem; font-weight: 600; padding: 0.1rem 0.45rem;
           border-radius: 4px; background: rgba(15,27,45,0.06); color: #5B6573; }}
  .chip.good {{ background: rgba(31,138,91,0.12); color: #1C7A51; }}
  .chip.bad {{ background: rgba(209,69,59,0.12); color: #B23A31; }}
  .pos {{ color: #1C7A51 !important; }}
  .neg {{ color: #C8402F !important; }}

  /* tables */
  table.clean {{ width: 100%; border-collapse: collapse; font-size: 0.8rem; font-variant-numeric: tabular-nums; }}
  table.clean th {{ text-align: right; font-weight: 600; color: #6B7685; font-size: 0.72rem;
                    padding: 0.45rem 0.6rem; border-bottom: 1px solid rgba(15,27,45,0.1); }}
  table.clean td {{ text-align: right; padding: 0.45rem 0.6rem; border-bottom: 1px solid rgba(15,27,45,0.05);
                    color: #1E2A3A; }}
  table.clean th:first-child, table.clean td:first-child {{ text-align: left; color: #4A5563; }}
  table.clean td.hl {{ font-weight: 700; color: #0F1B2D; }}
  table.clean tr.changed td {{ background: rgba(200,137,26,0.08); }}

  /* widgets */
  button[data-variant="pills"] {{ background: rgba(255,255,255,0.7); }}
  button[data-variant="pills"][data-selected="true"] {{ background: #13243A !important; color: #fff !important;
                                                       border-color: #13243A !important; }}
  button[data-variant="pills"][data-selected="true"] * {{ color: #fff !important; }}
  button[data-variant="segmented_control"][data-selected="true"] {{ background: #fff !important;
      box-shadow: 0 1px 3px rgba(15,27,45,0.14); color: #0F1B2D !important; font-weight: 600; }}
  [data-testid="stSliderThumbValue"], [data-testid="stSliderTickBar"] {{ display: none; }}
  .st-key-panel [role="radiogroup"]:has(button[data-variant="segmented_control"]) {{ flex-wrap: nowrap;
      background: rgba(15,27,45,0.05); border-radius: 7px; padding: 3px; gap: 2px; }}
  .st-key-panel button[data-variant="segmented_control"] {{ flex: 1 1 0; white-space: nowrap; padding: 4px 1px;
      font-size: 0.72rem; letter-spacing: -0.01em; min-height: 1.85rem; border: none !important; background: transparent; border-radius: 5px !important; }}
  .st-key-panel button[data-variant="pills"] {{ padding: 2px 11px; font-size: 0.76rem; min-height: 1.8rem;
      border-radius: 5px !important; }}
  .st-key-trend {{ background: rgba(255,255,255,0.55); border: 1px solid rgba(15,27,45,0.08);
                   border-radius: 6px; padding: 0.6rem 0.75rem; }}
  .stTabs [data-baseweb="tab-list"] {{ gap: 0.15rem; background: rgba(15,27,45,0.05); padding: 0.25rem;
                                       border-radius: 7px; width: fit-content; }}
  .stTabs [data-baseweb="tab"] {{ height: 1.85rem; padding: 0 0.8rem; border-radius: 5px; font-size: 0.78rem; }}
  .stTabs [aria-selected="true"] {{ background: #fff; box-shadow: 0 1px 3px rgba(15,27,45,0.12); }}
  .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}
  @media (max-width: 1250px) {{ .grid {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }} }}
  @media (max-width: 700px) {{ .grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  .stButton button {{ border-radius: 6px; font-size: 0.8rem; }}
  [data-baseweb="select"] > div {{ border-radius: 6px; font-size: 0.8rem; }}
</style>
""",
    unsafe_allow_html=True,
)


# --- Data and computation -----------------------------------------------------------
@st.cache_data(ttl=24 * 3600, show_spinner="Downloading prices from Yahoo Finance and rates from FRED...")
def load_data() -> s.MarketData:
    return s.prepare_data(s.download_prices(), s.download_tbill())


@st.cache_data(show_spinner="Running the backtest...", max_entries=64)
def compute(_data: s.MarketData, settings: s.Settings) -> s.Result:
    return s.run_strategy(_data, settings)


# --- Small helpers ------------------------------------------------------------------
@lru_cache(maxsize=None)
def data_uri(filename: str) -> str:
    path = ASSETS_DIR / filename
    mime = "image/png" if path.suffix == ".png" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def label(text: str) -> None:
    html(f'<div class="label">{text}</div>')


def fmt(row: str, value: float) -> str:
    if pd.isna(value):
        return "–"
    if abs(value) < 1e-8:
        value = 0.0
    return f"{value:.2%}" if row in PERCENT_ROWS else f"{value:.2f}"


def strategy_label(settings: s.Settings) -> str:
    if settings.method != s.FIXED:
        return settings.method
    name = f"{settings.value_weight:.0%} VLUE / {1 - settings.value_weight:.0%} MTUM"
    return name + " + trend" if settings.trend_filter else name


def chip(text: str, tone: str = "") -> str:
    return f'<span class="chip {tone}">{escape(text)}</span>'


def card(title: str, value: str, chip_html: str, tip: str) -> str:
    return (f'<div class="glass card" title="{escape(tip)}"><small>{title}</small>'
            f'<div class="value">{value}</div>{chip_html}</div>')


def html_table(frame: pd.DataFrame, highlight: str | None = None, changed: list[bool] | None = None) -> str:
    head = "".join(f"<th>{escape(str(c))}</th>" for c in [""] + list(frame.columns))
    rows = []
    for i, (index, row) in enumerate(frame.iterrows()):
        cells = "".join(
            f'<td class="{"hl" if c == highlight else ""}">{escape(str(v))}</td>' for c, v in row.items()
        )
        cls = ' class="changed"' if changed and changed[i] else ""
        rows.append(f"<tr{cls}><td>{escape(str(index))}</td>{cells}</tr>")
    return f'<table class="clean"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


# --- Assumptions panel -----------------------------------------------------------------
# Widgets read their defaults from BASE. "Reset" gives every widget a new key, which
# makes Streamlit draw it again with its default value.
st.session_state.setdefault("form_version", 0)


def key(name: str) -> str:
    return f"{name}_{st.session_state.form_version}"


def reset() -> None:
    st.session_state.form_version += 1


def team_html() -> str:
    items = []
    for name, number, photo in TEAM:
        if photo:
            avatar = f'<img src="{data_uri("team/" + photo)}" alt="">'
        else:
            initials = "".join(part[0] for part in name.split()[:2])
            avatar = f'<div class="initials">{initials}</div>'
        items.append(f'<div class="member">{avatar}<span>{escape(name)}</span><span>{number}</span></div>')
    return '<div class="team">' + "".join(items) + "</div>"


panel_column, main_column = st.columns([1.1, 3.2], gap="large")

with panel_column, st.container(key="panel"):
    html(f'<div class="brand"><img src="{data_uri("nova_sbe_black.png")}" alt="Nova SBE">'
         f"<div>{COURSE}<br>{GROUP}</div></div>")

    label("Allocation rule")
    method = st.segmented_control(
        "Allocation rule", s.METHODS, default=BASE.method, required=True, format_func=METHOD_LABELS.get,
        key=key("method"), width="stretch", label_visibility="collapsed",
    )
    trend_filter = False
    moving_average_window = BASE.moving_average_window
    estimation_window = BASE.estimation_window
    if method == s.FIXED:
        value_weight = st.session_state.get(key("value_weight"), int(BASE.value_weight * 100))
        html(f'<div class="row"><span class="hint">VLUE / MTUM split</span>'
             f"<b>{value_weight} / {100 - value_weight}</b></div>")
        value_weight = st.slider("VLUE weight", 0, 100, int(BASE.value_weight * 100), step=5,
                                 key=key("value_weight"), label_visibility="collapsed")
        html('<div class="split">'
             f'<div style="width:{value_weight}%;background:{charts.COLORS[s.VALUE]}">'
             f'{"VLUE" if value_weight >= 15 else ""}</div>'
             f'<div style="width:{100 - value_weight}%;background:{charts.COLORS[s.MOMENTUM]}">'
             f'{"MTUM" if value_weight <= 85 else ""}</div></div>')

        with st.container(key="trend"):
            text_col, toggle_col = st.columns([4, 1], vertical_alignment="center")
            text_col.markdown("**Trend filter**  \n"
                              '<span class="hint">Move to T-bills below the moving average</span>',
                              unsafe_allow_html=True)
            trend_filter = toggle_col.toggle("Trend filter", BASE.trend_filter, key=key("trend_filter"),
                                             label_visibility="collapsed")
            if trend_filter:
                moving_average_window = st.segmented_control(
                    "Moving average", MOVING_AVERAGE_WINDOWS, default=BASE.moving_average_window,
                    required=True, format_func=lambda m: f"{m} m", key=key("ma_window"), width="stretch",
                    help="Length of the moving average, in months. Faber (2007) uses 10.",
                )
    else:
        value_weight = int(BASE.value_weight * 100)
        goal = "maximize the Sharpe ratio" if method == s.MAX_SHARPE else "minimize volatility"
        html(f'<div class="hint">VLUE weight re-estimated at each rebalancing date to {goal} '
             "over the previous months only.</div>")
        estimation_window = st.segmented_control(
            "Estimation window", ESTIMATION_WINDOWS, default=BASE.estimation_window, required=True,
            format_func=lambda m: f"{m} m", key=key("estimation_window"), width="stretch",
            help="Months of past returns used to choose the weights. The notebook uses 36.",
        )

    label("Rebalancing")
    rebalancing = st.pills("Rebalancing", list(s.REBALANCING), default=BASE.rebalancing, required=True,
                           key=key("rebalancing"), label_visibility="collapsed")

    cost_bp = st.session_state.get(key("cost_bp"), int(BASE.cost_bp))
    html(f'<div class="row"><div class="label">Transaction cost</div><b>{cost_bp} bp</b></div>')
    cost_bp = st.slider("Transaction cost", 0, COST_MAX, int(BASE.cost_bp), step=1, key=key("cost_bp"),
                        label_visibility="collapsed")
    html(f'<div class="ends"><span>0 bp</span><span>{COST_MAX} bp</span></div>')

    label("Sample")
    start_col, arrow_col, end_col = st.columns([5, 1, 5], vertical_alignment="center")
    start = start_col.selectbox("Start", MONTH_ENDS[:-MIN_MONTHS], index=0, key=key("start"),
                                format_func=lambda d: d.strftime("%b %Y"), label_visibility="collapsed")
    arrow_col.markdown('<div style="text-align:center;color:#8A94A2">→</div>', unsafe_allow_html=True)
    end_options = [d for d in MONTH_ENDS if d >= start + pd.offsets.MonthEnd(MIN_MONTHS)]
    end = end_col.selectbox("End", end_options, index=len(end_options) - 1, key=key("end"),
                            format_func=lambda d: d.strftime("%b %Y"), label_visibility="collapsed")
    html('<div class="hint">Bought at the end of the start month; at least 24 months.</div>')

    st.button("Reset to base case", on_click=reset, width="stretch")

    label(GROUP)
    html(team_html())

settings = s.Settings(
    method=method,
    value_weight=value_weight / 100,
    rebalancing=rebalancing,
    cost_bp=float(cost_bp),
    trend_filter=trend_filter,
    start=pd.Timestamp(start),
    end=pd.Timestamp(end),
    estimation_window=estimation_window,
    moving_average_window=moving_average_window,
)

# --- Main column ----------------------------------------------------------------------
with main_column:
    html(f'<div class="overline">Nova SBE · {COURSE} · {GROUP}</div>')
    st.title("Value & Momentum")

    try:
        data = load_data()
    except Exception:
        st.error("The market data could not be downloaded from Yahoo Finance or FRED. "
                 "Please refresh the page in a minute.")
        st.stop()

    result = compute(data, settings)
    name = strategy_label(settings)
    stats = result.statistics
    ours, spy = stats[s.STRATEGY], stats[s.BENCHMARK]
    first_month, last_month = result.returns.index[0], result.returns.index[-1]

    html(f'<div class="lede">A long-only portfolio of two US factor ETFs, VLUE and MTUM, against the S&amp;P 500. '
         f"Monthly data, returns net of costs, {first_month:%b %Y} to {last_month:%b %Y}.</div>")
    for note in result.notes:
        html(f'<div class="note">{escape(note)}</div>')

    # Hero
    wealth, spy_wealth = 1 + ours["Cumulative return"], 1 + spy["Cumulative return"]
    gap = wealth - spy_wealth
    html(
        f'<div class="glass hero" style="margin-top:0.4rem"><div><small>1 USD invested in '
        f'{result.formation:%B %Y} is now</small><div class="big">{wealth:.2f}<span>USD</span></div></div>'
        f'<div class="side">'
        f'<div><small>SPY</small><b>{spy_wealth:.2f}</b></div>'
        f'<div><small>Gap</small><b class="{"pos" if gap >= 0 else "neg"}">{gap:+.2f}</b></div>'
        f'<div><small>Alpha t-stat</small><b>{ours["Alpha t-statistic"]:.2f}</b></div>'
        f"</div></div>"
    )

    # Headline measures
    def diff_chip(row: str, percent: bool, lower_is_better: bool = False) -> str:
        d = ours[row] - spy[row]
        better = d < 0 if lower_is_better else d > 0
        text = f"{d * 100:+.2f} pp vs SPY" if percent else f"{d:+.2f} vs SPY"
        return chip(text, "good" if better else "bad")

    html('<div class="grid">' + "".join([
        card("Return", fmt("Annualized avg. return", ours["Annualized avg. return"]),
             diff_chip("Annualized avg. return", True), "Annualized average return: mean monthly log return × 12."),
        card("Volatility", fmt("Annualized volatility", ours["Annualized volatility"]),
             diff_chip("Annualized volatility", True, lower_is_better=True),
             "Annualized volatility: standard deviation of monthly returns × √12."),
        card("Sharpe ratio", fmt("Sharpe ratio", ours["Sharpe ratio"]), diff_chip("Sharpe ratio", False),
             "Annualized excess return over T-bills per unit of annualized volatility."),
        card("Alpha", fmt("Alpha (annualized)", ours["Alpha (annualized)"]),
             chip(f"t-stat {ours['Alpha t-statistic']:.2f}"),
             "Annualized return not explained by exposure to SPY. |t| above 2 is roughly significant at 5%."),
        card("Beta", fmt("Beta", ours["Beta"]), chip("vs SPY"),
             "Sensitivity to SPY: cov / var of monthly excess returns. Not annualized."),
        card("Information ratio", fmt("Information ratio", ours["Information ratio"]),
             chip(f"TE {fmt('Tracking error', ours['Tracking error'])}"),
             "Annualized return over SPY divided by tracking error."),
    ]) + "</div>")

    with st.container(key="chart"):
        performance, risk, holdings, calendar, method_tab = st.tabs(
            ["Performance", "Risk", "Holdings", "Calendar years", "Methodology"]
        )

        with performance:
            toggles = st.columns([1.4, 1, 3])
            show_components = toggles[0].toggle("Show VLUE and MTUM")
            log_scale = toggles[1].toggle("Log scale")
            st.plotly_chart(charts.wealth_chart(result, name, show_components, log_scale), config=PLOT_CONFIG)
            table = pd.DataFrame(
                {(name if c == s.STRATEGY else c): [fmt(r, stats.loc[r, c]) for r in TABLE_ROWS]
                 for c in stats.columns},
                index=TABLE_ROWS,
            )
            html(html_table(table, highlight=name))
            st.caption("Growth of 1 USD from the start date, net of costs; SPY, VLUE and MTUM are bought once "
                       "with the same entry cost. Means ×12, volatilities ×√12, Sharpe and alpha over the "
                       "3-month T-bill (FRED TB3MS, lagged one month). Beta is not annualized.")

        with risk:
            left, right = st.columns(2, gap="large")
            with left:
                label("Drawdown from previous peak")
                st.plotly_chart(charts.drawdown_chart(result, name), config=PLOT_CONFIG)
            with right:
                label("Rolling 36-month Sharpe ratio")
                if len(result.returns) > 36:
                    st.plotly_chart(charts.rolling_sharpe_chart(result, name), config=PLOT_CONFIG)
                else:
                    st.caption("The sample is too short for a 36-month window.")

        with holdings:
            backtest = result.backtest
            years = len(backtest) / s.PERIODS_PER_YEAR
            rebalances = backtest[backtest["Rebalanced"]]
            html('<div class="grid" style="grid-template-columns:repeat(4,minmax(0,1fr));margin-top:0.3rem">'
                 + "".join([
                     card("Rebalancing dates", f"{len(rebalances)}", "", ""),
                     card("Avg. turnover", f"{rebalances['Turnover'].mean():.2%}" if len(rebalances) else "–",
                          chip("per rebalancing"), "Sum of absolute weight changes."),
                     card("Total cost", f"{backtest['Cost'].sum():.2%}", chip("incl. first purchase"), ""),
                     card("Cost per year", f"{backtest['Cost'].sum() / years:.3%}", "", ""),
                 ]) + "</div>")
            label("Weights at month-end, before trading")
            st.plotly_chart(charts.weights_chart(result), config=PLOT_CONFIG)
            label("Turnover at each trade")
            st.plotly_chart(charts.turnover_chart(result), config=PLOT_CONFIG)

        with calendar:
            yearly = s.calendar_year_returns(result.returns)
            st.plotly_chart(charts.calendar_chart(yearly, name), config=PLOT_CONFIG)
            year_table = pd.DataFrame({
                name: yearly[s.STRATEGY].map("{:.1%}".format),
                s.BENCHMARK: yearly[s.BENCHMARK].map("{:.1%}".format),
                "Difference": (yearly[s.STRATEGY] - yearly[s.BENCHMARK]).map("{:+.1%}".format),
            })
            year_table.index = year_table.index.astype(str)
            html(html_table(year_table, highlight=name))
            beat = int((yearly[s.STRATEGY] > yearly[s.BENCHMARK]).sum())
            st.caption(f"Ahead of SPY in {beat} of {len(yearly)} calendar years. First and last years may be partial.")

        with method_tab:
            label("Assumptions in use")
            rows = [
                ("Allocation rule", METHOD_LABELS[settings.method], METHOD_LABELS[BASE.method]),
                ("VLUE / MTUM target",
                 f"{settings.value_weight:.0%} / {1 - settings.value_weight:.0%}" if settings.method == s.FIXED
                 else "Estimated", f"{BASE.value_weight:.0%} / {1 - BASE.value_weight:.0%}"),
                ("Estimation window", f"{settings.estimation_window} months" if settings.method != s.FIXED else "–",
                 "–"),
                ("Trend filter", f"On, {settings.moving_average_window}-month average" if settings.trend_filter
                 else "Off", "Off"),
                ("Rebalancing", settings.rebalancing, BASE.rebalancing),
                ("Transaction cost", f"{settings.cost_bp:.0f} bp per unit of turnover",
                 f"{BASE.cost_bp:.0f} bp per unit of turnover"),
                ("Portfolio formed", f"{result.formation:%b %Y}", f"{BASE.start:%b %Y}"),
                ("Returns", f"{first_month:%b %Y} – {last_month:%b %Y} ({len(result.returns)} months)",
                 "Feb 2014 – Dec 2025 (143 months)"),
                ("Benchmark", "SPY, bought once, same entry cost", "SPY, bought once, same entry cost"),
            ]
            frame = pd.DataFrame([(a, b) for _, a, b in rows], index=[r[0] for r in rows],
                                 columns=["This run", "Base case (prospectus)"])
            html(html_table(frame, changed=[a != b for _, a, b in rows]))
            st.caption("Highlighted rows differ from the base case. Every setting is checked by the tests in "
                       "the repository's tests folder.")

            st.markdown(
                f"""
**Data.** Daily prices adjusted for splits and dividends from Yahoo Finance (`yfinance`), converted to
month-end prices, and the 3-month Treasury bill rate (TB3MS) from FRED. Both are downloaded when the app
starts; no data files are stored.

**Timing.** Monthly log returns. The portfolio is bought at the close of the start month. The T-bill rate for
month *t* is the value published for month *t−1*, the trend signal used in month *t* is the one from the end of
month *t−1*, and optimized weights use only returns up to the rebalancing date, so no decision uses future data.

**Trading.** Weights drift between rebalancing dates and are traded back to target at each rebalancing
month-end, at the chosen cost per unit of turnover (sum of absolute weight changes). No trade on the last date.
Optimized weights come from a grid search over the VLUE weight (0–100% in 0.1% steps): no shorting, no leverage.

**Measures.** Average return = mean monthly log return × 12; volatility = monthly standard deviation × √12.
Sharpe = annualized mean excess return / annualized volatility of excess returns. Beta = cov / var of monthly
excess returns against SPY, not annualized. Alpha = mean excess return not explained by beta, × 12.
Information ratio = annualized return over SPY / tracking error.

**Limitations.** Twelve years with no 2008-style bear market, one historical path, VLUE changed index in 2015,
and two long-only US equity funds cannot diversify away market risk. Past performance does not predict future
returns.

**Source.** Every calculation follows the group notebook `{NOTEBOOK_NAME}`. Code and tests:
[{GITHUB_URL.removeprefix("https://")}]({GITHUB_URL}).
                """
            )
