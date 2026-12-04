"""Value & Momentum: interactive backtest of the 50/50 VLUE/MTUM strategy.

Run locally with:  streamlit run app.py
All calculations live in strategy.py and match value_momentum_backtest.ipynb.
This file only draws the page.
"""

from __future__ import annotations

import base64
import hashlib
from functools import lru_cache
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import charts
import strategy as s

GITHUB_URL = "https://github.com/duarterito/value-momentum-app"
APP_URL = "https://value-momentum-app.streamlit.app"
NOTEBOOK_NAME = "value_momentum_backtest.ipynb"
COURSE = "2270 Financial Modeling"
GROUP = "Group D"
ASSETS_DIR = Path(__file__).parent / "assets"
TEAM = [  # (name, student number, photo); same order as the notebook
    ("João Gomes", "56544", "joao_gomes.jpg"),
    ("Derek Lesbats", "72502", "derek_lesbats.jpg"),
    ("Alexander Elgazar", "79070", "alexander_elgazar.jpg"),
    ("Duarte Rito", "79894", "duarte_rito.jpg"),
    ("Albert Andersen", "80755", "albert_andersen.jpg"),
    ("Alexander Brodbeck", "82472", "alexander_brodbeck.jpg"),
]

st.set_page_config(page_title="Value & Momentum · Nova SBE", layout="wide", initial_sidebar_state="collapsed")

PLOT_CONFIG = {  # zoom by dragging, double-click to reset; toolbar on hover with only the zoom tools
    "displaylogo": False,
    "scrollZoom": False,
    "doubleClick": "reset",
    "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d", "toImage"],
}
MONTH_ENDS = list(pd.date_range(s.EVALUATION_START, s.EVALUATION_END, freq="ME"))
MIN_MONTHS = 24
COST_MAX = 50
ESTIMATION_WINDOWS = [24, 36, 48, 60]
MOVING_AVERAGE_WINDOWS = [6, 8, 10, 12]
METHOD_LABELS = {s.FIXED: "Fixed", s.MAX_SHARPE: "Max Sharpe", s.MIN_VARIANCE: "Min variance"}
BASE = s.Settings()

PERCENT_ROWS = ["Annualized avg. log return", "CAGR", "Cumulative return", "Annualized volatility",
                "Alpha (annualized)", "Tracking error", "Maximum drawdown"]
TABLE_ROWS = ["Annualized avg. log return", "CAGR", "Annualized volatility", "Sharpe ratio",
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
  .titlebar {{ padding: 0.15rem 0 0.4rem; }}
  .titlebar h1 {{ padding: 0 !important; margin: 0; }}
  .tag {{ display: block; font-size: 0.85rem; font-weight: 500; color: #5B6573; margin-top: 0.2rem; }}
  .lede {{ color: #4A5563; font-size: 0.85rem; max-width: 60rem; margin: 0.2rem 0 1rem; }}
  .note {{ color: #2A5DB8; font-size: 0.8rem; }}
  .label {{ font-size: 0.82rem; color: #1E2A3A; font-weight: 600; padding-top: 0.45rem; }}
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
  .split div {{ display: flex; align-items: center; justify-content: center; color: #1E2A3A;
                white-space: nowrap; overflow: hidden; transition: width 0.3s ease; }}

  /* hero and metric cards */
  .hero {{ display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap; gap: 1rem; }}
  .hero small {{ display: block; font-size: 0.7rem; color: #6B7685; }}
  .hero .big {{ font-size: 2.45rem; font-weight: 800; letter-spacing: -0.04em; color: #0F1B2D; line-height: 1.05; }}
  .hero .big span {{ font-size: 0.85rem; font-weight: 500; color: #6B7685; letter-spacing: 0; margin-left: 0.35rem; }}
  .hero .side {{ display: flex; gap: 2.75rem; }}
  .hero .side b {{ display: block; font-size: 1.2rem; font-weight: 700; color: #0F1B2D; letter-spacing: -0.02em; }}
  .grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1rem; margin: 1rem 0; }}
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
  table.clean tr.changed td {{ background: rgba(47,111,219,0.07); }}

  /* widgets: neutral by default, dark blue for rebalancing, light blue for costs */
  [data-testid="stSliderThumbValue"], [data-testid="stSliderTickBar"] {{ display: none; }}

  [role="radiogroup"]:has(button[data-variant="segmented_control"]) {{ flex-wrap: nowrap;
      background: rgba(15,27,45,0.05); border-radius: 7px; padding: 3px; gap: 2px; }}
  button[data-variant="segmented_control"] {{ flex: 1 1 0; white-space: nowrap; padding: 4px 1px;
      font-size: 0.74rem; min-height: 1.85rem; border: none !important; background: transparent;
      border-radius: 5px !important; color: #4A5563; }}
  button[data-variant="segmented_control"][data-selected="true"] {{ background: #fff !important;
      color: #0F1B2D !important; font-weight: 600; box-shadow: 0 1px 3px rgba(15,27,45,0.14); }}

  .st-key-panel button[data-variant="pills"] {{ padding: 2px 12px; font-size: 0.78rem; min-height: 1.85rem;
      border-radius: 7px !important; background: #fff; border: 1px solid #DDE3EA !important; color: #4A5563; }}
  .st-key-panel button[data-variant="pills"][data-selected="true"] {{ background: #2F6FDB !important;
      border-color: #2F6FDB !important; color: #fff !important; font-weight: 600; }}
  .st-key-panel button[data-variant="pills"][data-selected="true"] * {{ color: #fff !important; }}

  .st-key-trend {{ background: rgba(255,255,255,0.55); border: 1px solid rgba(15,27,45,0.08);
                   border-radius: 6px; padding: 0.6rem 0.75rem; }}

  /* tabs: plain underline */
  .stTabs [data-baseweb="tab-list"] {{ gap: 1.4rem; background: none; padding: 0;
      border-bottom: 1px solid rgba(15,27,45,0.08); }}
  .stTabs [data-baseweb="tab"] {{ height: 2.3rem; padding: 0; background: none !important; border: none;
      box-shadow: none; font-size: 0.82rem; color: #6B7685; }}
  .stTabs [aria-selected="true"] {{ color: #2F6FDB !important; box-shadow: inset 0 -2px 0 #2F6FDB !important; }}
  .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}
  @media (max-width: 700px) {{ .grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  .stButton button {{ border-radius: 7px; font-size: 0.8rem; font-weight: 500; min-height: 2.1rem;
      background: #fff; color: #1E2A3A; border: 1px solid #DDE3EA; box-shadow: 0 1px 2px rgba(15,27,45,0.04);
      transition: border-color 0.15s, color 0.15s; }}
  [data-testid="stElementToolbar"] {{ display: none; }}
  .stButton button[data-testid="stBaseButton-tertiary"] {{ border: none; background: transparent; box-shadow: none;
      color: #6B7685; font-size: 0.76rem; min-height: 1.6rem; padding: 0 0.2rem; }}
  .stButton button[data-testid="stBaseButton-tertiary"]:hover {{ color: #2F6FDB; background: transparent; }}
  div[role="dialog"] {{ border-radius: 12px; }}
  .stButton button:hover {{ border-color: #93C0F2; color: #2F6FDB; background: #fff; }}
  .stButton button:active, .stButton button:focus:not(:active) {{ border-color: #2F6FDB; color: #2F6FDB;
      background: #F3F7FE; }}
  [data-baseweb="select"] > div, [data-testid="stNumberInputContainer"] {{ border-radius: 7px !important;
      font-size: 0.8rem; background: #fff; border-color: #DDE3EA !important; }}
  [data-testid="stNumberInputContainer"] input {{ font-size: 0.8rem; }}
  [data-testid="stNumberInputContainer"] button {{ background: transparent !important; color: #6B7685; }}
  [data-testid="stNumberInputContainer"] button:hover {{ color: #2F6FDB !important; background: #F3F7FE !important; }}
  [data-testid="stWidgetLabel"] p {{ font-size: 0.82rem !important; font-weight: 600; color: #1E2A3A; }}
  [data-testid="stWidgetLabel"] {{ margin-bottom: 0.15rem; }}
  .stCheckbox label p, [data-testid="stToggle"] label p {{ font-size: 0.8rem; color: #4A5563; }}
</style>
""",
    unsafe_allow_html=True,
)


# --- Data and computation -----------------------------------------------------------
# Fingerprint of the engine code. Passing it to every cached function means a change to strategy.py
# clears old cached results instead of serving them to the new code.
ENGINE = hashlib.sha1(Path(s.__file__).read_bytes()).hexdigest()[:12]


@st.cache_data(ttl=24 * 3600, show_spinner="Downloading prices from Yahoo Finance and rates from FRED...")
def load_data(engine: str = ENGINE) -> s.MarketData:
    return s.prepare_data(s.download_prices(), s.download_tbill())


@st.cache_data(show_spinner="Running the backtest...", max_entries=64)
def compute(_data: s.MarketData, settings: s.Settings, engine: str = ENGINE) -> s.Result:
    return s.run_strategy(_data, settings)


@st.cache_data(show_spinner="Simulating 10,000 paths...", max_entries=32)
def outlook(_result: s.Result, settings: s.Settings, years: int, initial: float, cautious: bool,
            engine: str = ENGINE):
    return s.monte_carlo(_result, years=years, initial=initial, cautious=cautious)


# --- Small helpers ------------------------------------------------------------------
@lru_cache(maxsize=None)
def data_uri(filename: str) -> str:
    path = ASSETS_DIR / filename
    mime = "image/png" if path.suffix == ".png" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def chart(fig: go.Figure, title: str, key: str) -> None:
    """Draw a chart with an Expand button that opens it large in a pop-up you can zoom and pan."""
    with st.container(horizontal=True, horizontal_alignment="right"):
        expand = st.button("Expand", key=f"{key}_expand", icon=":material/open_in_full:", type="tertiary")
    st.plotly_chart(fig, config=PLOT_CONFIG, key=f"{key}_inline")
    if expand:
        def popup() -> None:
            big = go.Figure(fig)
            big.update_layout(height=640)
            st.plotly_chart(big, config=PLOT_CONFIG, key=f"{key}_popup")
            st.caption("Drag to zoom in, double-click to reset. Press Esc or click outside to close.")
        st.dialog(title, width=1200)(popup)()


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
             f'<div style="width:{100 - value_weight}%;background:{charts.COLORS[s.MOMENTUM]};color:#fff">'
             f'{"MTUM" if value_weight <= 85 else ""}</div></div>')

        with st.container(key="trend"):
            text_col, toggle_col = st.columns([4, 1], vertical_alignment="center")
            text_col.markdown("**Trend filter**  \n"
                              '<span class="hint">Hold T-bills when an ETF trades below its average price</span>',
                              unsafe_allow_html=True)
            trend_filter = toggle_col.toggle("Trend filter", BASE.trend_filter, key=key("trend_filter"),
                                             label_visibility="collapsed")
            if trend_filter:
                moving_average_window = st.segmented_control(
                    "Moving average", MOVING_AVERAGE_WINDOWS, default=BASE.moving_average_window,
                    required=True, format_func=lambda m: f"{m} m", key=key("ma_window"), width="stretch",
                    help="Months used for the average price. Faber (2007) uses 10.",
                )
    else:
        value_weight = int(BASE.value_weight * 100)
        goal = "the best return per unit of risk" if method == s.MAX_SHARPE else "the lowest risk"
        html(f'<div class="hint">At each rebalancing the split is reset to give {goal}, '
             "based only on past returns.</div>")
        estimation_window = st.segmented_control(
            "Estimation window", ESTIMATION_WINDOWS, default=BASE.estimation_window, required=True,
            format_func=lambda m: f"{m} m", key=key("estimation_window"), width="stretch",
            help="How many past months are used to pick the split. The notebook uses 36.",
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
    html('<div class="hint">Minimum 24 months.</div>')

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
    html(f'<div class="titlebar"><h1>Value &amp; Momentum</h1><span class="tag">{COURSE} · {GROUP}</span></div>')

    try:
        data = load_data(ENGINE)
    except Exception:
        st.error("The market data could not be downloaded from Yahoo Finance or FRED. "
                 "Please refresh the page in a minute.")
        st.stop()

    result = compute(data, settings, ENGINE)
    name = strategy_label(settings)
    stats = result.statistics
    ours, spy = stats[s.STRATEGY], stats[s.BENCHMARK]
    first_month, last_month = result.returns.index[0], result.returns.index[-1]


    # Hero
    wealth, spy_wealth = 1 + ours["Cumulative return"], 1 + spy["Cumulative return"]
    gap = wealth - spy_wealth
    html(
        f'<div class="glass hero" style="margin-top:0.4rem"><div><small>1 USD invested in '
        f'{result.formation:%B %Y} is now</small><div class="big">{wealth:.2f}<span>USD</span></div></div>'
        f'<div class="side">'
        f'<div><small>SPY</small><b>{spy_wealth:.2f}</b></div>'
        f'<div><small>Difference</small><b class="{"pos" if gap >= 0 else "neg"}">{gap:+.2f}</b></div>'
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
        card("Return", fmt("Annualized avg. log return", ours["Annualized avg. log return"]),
             diff_chip("Annualized avg. log return", True), "Average monthly log return, times 12."),
        card("Volatility", fmt("Annualized volatility", ours["Annualized volatility"]),
             diff_chip("Annualized volatility", True, lower_is_better=True),
             "How much returns swing in a year. Lower means a calmer ride."),
        card("Sharpe ratio", fmt("Sharpe ratio", ours["Sharpe ratio"]), diff_chip("Sharpe ratio", False),
             "Return above T-bills for each unit of risk. Higher is better."),
        card("Alpha", fmt("Alpha (annualized)", ours["Alpha (annualized)"]),
             chip(f"t-stat {ours['Alpha t-statistic']:.2f}"),
             "Yearly return not explained by following the market. A t-stat beyond ±2 means it is unlikely to be luck."),
        card("Beta", fmt("Beta", ours["Beta"]), chip("vs SPY"),
             "How much the portfolio moves when SPY moves by 1%. Not annualized."),
        card("Information ratio", fmt("Information ratio", ours["Information ratio"]),
             chip(f"TE {fmt('Tracking error', ours['Tracking error'])}"),
             "Extra return over SPY for each unit of difference from SPY (tracking error, TE)."),
    ]) + "</div>")

    html(f'<div class="lede">Two US stock ETFs, VLUE (cheap stocks) and MTUM (recent winners), compared with '
         f"the S&amp;P 500 (SPY). Monthly returns after trading costs, {first_month:%b %Y} to {last_month:%b %Y}."
         + "".join(f'<br><span class="note">{escape(n)}</span>' for n in result.notes) + "</div>")

    with st.container(key="chart"):
        performance, risk, holdings, calendar, future, method_tab = st.tabs(
            ["Performance", "Risk", "Holdings", "Calendar years", "10-year outlook", "Methodology"]
        )

        with performance:
            toggles = st.columns([1.4, 1, 3])
            show_components = toggles[0].toggle("Show VLUE and MTUM")
            log_scale = toggles[1].toggle("Log scale")
            chart(charts.wealth_chart(result, name, show_components, log_scale), "Growth of 1 USD", "wealth")
            table = pd.DataFrame(
                {(name if c == s.STRATEGY else c): [fmt(r, stats.loc[r, c]) for r in TABLE_ROWS]
                 for c in stats.columns},
                index=TABLE_ROWS,
            )
            html(html_table(table, highlight=name))
            st.caption("Growth of 1 USD after costs. SPY, VLUE and MTUM are bought once and held. "
                       "The risk-free rate is the 3-month US T-bill. Beta is not annualized. "
                       "Drag across any chart to zoom in; double-click to zoom back out.")

            label("How certain are these numbers?")
            returns_, rf_ = result.returns, result.risk_free
            certainty = {
                "Return gap vs SPY": s.difference_interval(returns_[s.STRATEGY] - returns_[s.BENCHMARK]),
                "Alpha": s.alpha_interval(returns_[s.STRATEGY], returns_[s.BENCHMARK], rf_),
                "VLUE alpha": s.alpha_interval(returns_[s.VALUE], returns_[s.BENCHMARK], rf_),
                "MTUM alpha": s.alpha_interval(returns_[s.MOMENTUM], returns_[s.BENCHMARK], rf_),
            }
            certainty_table = pd.DataFrame({
                "Per year": [f"{c['Estimate']:+.2%}" for c in certainty.values()],
                "95% range": [f"{c['Lower']:+.2%} to {c['Upper']:+.2%}" for c in certainty.values()],
                "t-stat": [f"{c['t-statistic']:.2f}" for c in certainty.values()],
                "Beyond luck?": ["Yes" if c["Lower"] > 0 or c["Upper"] < 0 else "No"
                                  for c in certainty.values()],
            }, index=list(certainty))
            html(html_table(certainty_table))
            gap = certainty["Return gap vs SPY"]
            st.caption(
                ("Return gap and alpha are for the strategy. The 95% range for the gap to SPY includes zero, so " if gap["Lower"] <= 0 <= gap["Upper"]
                 else "Return gap and alpha are for the strategy. The 95% range for the gap to SPY excludes zero, so ")
                + ("these years cannot show that the strategy is better or worse than SPY. "
                   if gap["Lower"] <= 0 <= gap["Upper"] else "the difference is unlikely to be luck alone. ")
                + "Ranges assume independent months, so read them as approximate.")

        with risk:
            left, right = st.columns(2, gap="large")
            with left:
                label("Fall from previous peak")
                chart(charts.drawdown_chart(result, name), "Fall from previous peak", "drawdown")
            with right:
                label("Sharpe ratio over the past 3 years")
                if len(result.returns) > 36:
                    chart(charts.rolling_sharpe_chart(result, name), "Sharpe ratio over the past 3 years", "rolling")
                else:
                    st.caption("Needs more than 3 years of data.")

            left, right = st.columns([1.6, 1], gap="large")
            with left:
                label("Worst fall")
                episodes = {}
                for column in [s.STRATEGY, s.BENCHMARK, s.VALUE, s.MOMENTUM]:
                    e = s.worst_drawdown(result.returns[column], result.formation)
                    episodes[name if column == s.STRATEGY else column] = [
                        f"{e['Maximum drawdown']:.1%}", f"{e['Peak']:%b %Y}", f"{e['Trough']:%b %Y}",
                        f"{e['Recovered']:%b %Y}" if e["Recovered"] is not None else "Not yet",
                        str(e["Months underwater"]) if e["Months underwater"] is not None else "–",
                    ]
                html(html_table(pd.DataFrame(episodes, index=["Fall", "Peak", "Low", "Recovered",
                                                              "Months underwater"]), highlight=name))
            with right:
                label("Do VLUE and MTUM diversify?")
                raw, residual = s.factor_correlations(data, result.returns.index)
                raw_low, raw_high = s.correlation_interval(raw, len(result.returns))
                res_low, res_high = s.correlation_interval(residual, len(result.returns))
                html('<div class="grid" style="grid-template-columns:repeat(2,minmax(0,1fr));margin-top:0.4rem">'
                     + card("Correlation", f"{raw:+.2f}", chip("raw returns"),
                            f"How closely the two ETFs move together, market moves included. 95% range {raw_low:+.2f} to {raw_high:+.2f}.")
                     + card("Correlation", f"{residual:+.2f}", chip("after removing the market"),
                            f"How the two move once the market's effect is taken out. 95% range {res_low:+.2f} to {res_high:+.2f}.")
                     + "</div>")
                st.caption("Both ETFs rise and fall with the market, so their raw correlation is high. "
                           "Once the market is taken out, they tend to move in opposite directions, "
                           "which is why holding both smooths the ride.")

        with holdings:
            backtest = result.backtest
            years = len(backtest) / s.PERIODS_PER_YEAR
            rebalances = backtest[backtest["Rebalanced"]]
            html('<div class="grid" style="grid-template-columns:repeat(4,minmax(0,1fr));margin-top:0.3rem">'
                 + "".join([
                     card("Rebalancing dates", f"{len(rebalances)}", "", ""),
                     card("Traded per rebalancing", f"{rebalances['Turnover'].mean():.2%}" if len(rebalances) else "–",
                          "", "Average share of the portfolio bought and sold."),
                     card("Total cost", f"{backtest['Cost'].sum():.2%}", chip("incl. first purchase"), ""),
                     card("Cost per year", f"{backtest['Cost'].sum() / years:.3%}", "", ""),
                 ]) + "</div>")
            label("Weights before each trade")
            chart(charts.weights_chart(result), "Weights before each trade", "weights")
            label("Share of the portfolio traded")
            chart(charts.turnover_chart(result), "Share of the portfolio traded", "turnover")

        with calendar:
            yearly = s.calendar_year_returns(result.returns)
            chart(charts.calendar_chart(yearly, name), "Calendar-year returns", "calendar")
            year_table = pd.DataFrame({
                name: yearly[s.STRATEGY].map("{:.1%}".format),
                s.BENCHMARK: yearly[s.BENCHMARK].map("{:.1%}".format),
                "Difference": (yearly[s.STRATEGY] - yearly[s.BENCHMARK]).map("{:+.1%}".format),
            })
            year_table.index = year_table.index.astype(str)
            html(html_table(year_table, highlight=name))
            beat = int((yearly[s.STRATEGY] > yearly[s.BENCHMARK]).sum())
            st.caption(f"Beat SPY in {beat} of {len(yearly)} years. The first and last years may be partial.")

        with future:
            controls = st.columns([1.1, 1.5, 1.5, 1.2], vertical_alignment="bottom")
            initial = controls[0].number_input("Amount invested (USD)", min_value=1_000, max_value=10_000_000,
                                               value=100_000, step=10_000, key="mc_initial")
            years = controls[1].segmented_control("Horizon", [5, 10, 20], default=10, required=True,
                                                  format_func=lambda y: f"{y} yrs", key="mc_years", width="stretch")
            scenario = controls[2].segmented_control("Expected returns", ["Historical", "Cautious"],
                                                     default="Historical", required=True, key="mc_scenario", width="stretch",
                                                     help="Cautious halves the historical return above T-bills.")
            summary, paths = outlook(result, settings, years, float(initial), scenario == "Cautious", ENGINE)
            ours_mc = summary[s.STRATEGY]
            html('<div class="grid" style="grid-template-columns:repeat(4,minmax(0,1fr))">' + "".join([
                card("Median outcome", f"{ours_mc['Median']:,.0f}",
                     chip(f"{ours_mc['Median annual return']:.1%} a year"), "Half the paths end above this."),
                card("Bad case", f"{ours_mc['Worst 5% (5th percentile)']:,.0f}", chip("worst 5%"),
                     "Only 1 in 20 paths ends below this."),
                card("Chance of losing money", f"{ours_mc['Probability of losing money']:.1%}", "",
                     "Share of paths that end below the amount invested."),
                card("Chance of beating SPY", f"{ours_mc['Probability strategy ends above SPY']:.0%}", "",
                     "Share of paths where the strategy ends above SPY."),
            ]) + "</div>")
            chart(charts.monte_carlo_chart(paths, float(initial), name), "Simulated wealth", "outlook")
            rows = ["Worst 5% (5th percentile)", "Median", "Best 5% (95th percentile)", "Median annual return",
                    "Probability of losing money", "Probability of a drawdown > 25%",
                    "Probability strategy ends above SPY"]
            mc_table = pd.DataFrame({
                (name if c == s.STRATEGY else c): [
                    "–" if pd.isna(summary.loc[r, c]) else
                    f"{summary.loc[r, c]:,.0f} USD" if ("percentile" in r or r == "Median") else
                    f"{summary.loc[r, c]:.1%}" for r in rows]
                for c in summary.columns}, index=rows)
            html(html_table(mc_table, highlight=name))
            st.caption(f"10,000 simulated paths of monthly returns drawn from the history of the selected period "
                       f"(same averages, volatility and correlation with SPY, seed 2270 as in the notebook). "
                       f"This shows the range of outcomes, not a forecast.")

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
            st.caption("Highlighted rows differ from the prospectus. Every setting is checked by automated tests.")

            st.markdown(
                f"""
**Data:** Prices come from Yahoo Finance and the T-bill rate from FRED, both downloaded live. Prices
include dividends.

**No hindsight:** Every decision uses only information available at that time: last month's T-bill rate,
last month's trend signal, and past returns for the optimized splits.

**Trading:** Between rebalancing dates the weights move with prices. On each rebalancing date the portfolio
is traded back to its target, and every trade pays the transaction cost. No short selling, no borrowing.

**Measures:** Returns and volatility are per year. Sharpe ratio = return above T-bills / volatility.
Beta = how much the portfolio moves with SPY. Alpha = return left after accounting for beta. Information
ratio = return above SPY / tracking error.

**Who it is for:** Long-term private investors with a horizon of ten years or more, who can accept falls
of 25% or more and years of trailing the S&P 500.

**Measured how certain:** With about 12 years of monthly data, each average has a margin of error. The
95% ranges under the Performance table show whether a result is clear or could be luck.

**Limits:** Only 12 years of data and no crisis as deep as 2008. Both ETFs are US stocks, so they fall
together in a crash. VLUE and MTUM were picked knowing they still exist today. SPY holds only large
companies, while the ETFs also hold mid-sized ones. Taxes are ignored, and every trade is assumed at the
month-end close. Past returns do not guarantee future returns.

**Source:** Same calculations as the group notebook `{NOTEBOOK_NAME}`. Code and tests:
[{GITHUB_URL.removeprefix("https://")}]({GITHUB_URL}).
                """
            )
