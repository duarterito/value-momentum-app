"""Value & Momentum: interactive backtest of the 50/50 VLUE/MTUM strategy.

Run locally with:  streamlit run app.py
All calculations live in strategy.py and match value_momentum_backtest.ipynb.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

import charts
import strategy as s

GITHUB_URL = "https://github.com/duarterito/value-momentum-app"
APP_URL = "https://value-momentum-app.streamlit.app"
NOTEBOOK_NAME = "value_momentum_backtest.ipynb"
COURSE = "2270 Financial Modeling"
GROUP = "Group D"
TEAM = [  # alphabetical by first name
    ("Albert Sylvester", "80755"),
    ("Alex Broedbek", "82472"),
    ("Alexander Elgazar", "79070"),
    ("Derek Lesbats", "72502"),
    ("Duarte Rito Mota Pinto", "79894"),
    ("Joao Ferreira Gomes", "56544"),
]

st.set_page_config(page_title="Value & Momentum · Nova SBE", layout="wide", initial_sidebar_state="expanded")
st.markdown(
    """
    <style>
      section[data-testid="stSidebar"] { width: 340px !important; min-width: 340px !important; }
      .block-container { padding-top: 2.5rem; padding-bottom: 3rem; max-width: 1240px; }
      [data-testid="stMetricValue"] { font-size: 1.6rem; }
      .overline { font-size: 0.75rem; letter-spacing: 0.12em; text-transform: uppercase;
                  color: #6B7685; margin-bottom: -0.6rem; }
      .side-label { font-size: 0.7rem; letter-spacing: 0.12em; text-transform: uppercase;
                    color: rgba(232, 237, 243, 0.55); margin: 1.1rem 0 0.1rem; }
      .split { display: flex; height: 1.6rem; border-radius: 0.4rem; overflow: hidden;
               font-size: 0.75rem; font-weight: 600; margin: -0.4rem 0 0.6rem; }
      .split div { display: flex; align-items: center; justify-content: center; color: #FFFFFF;
                   white-space: nowrap; overflow: hidden; transition: width 0.25s ease; }
      .team { font-size: 0.82rem; line-height: 1.7; color: rgba(232, 237, 243, 0.85); }
      .team span { color: rgba(232, 237, 243, 0.5); font-variant-numeric: tabular-nums; }
    </style>
    """,
    unsafe_allow_html=True,
)

PLOT_CONFIG = {"displayModeBar": False}
MONTH_ENDS = list(pd.date_range(s.EVALUATION_START, s.EVALUATION_END, freq="ME"))
MIN_MONTHS = 24

DEFAULTS = {
    "method": s.FIXED,
    "value_weight": 50,
    "rebalancing": "Quarterly",
    "cost_bp": 10,
    "trend_filter": False,
    "period": (s.EVALUATION_START, s.EVALUATION_END),
}

PERCENT_ROWS = ["Annualized avg. return", "CAGR", "Cumulative return", "Annualized volatility",
                "Alpha (annualized)", "Tracking error", "Maximum drawdown"]
TABLE_ROWS = ["Annualized avg. return", "CAGR", "Annualized volatility", "Sharpe ratio",
              "Alpha (annualized)", "Alpha t-statistic", "Beta", "Tracking error",
              "Information ratio", "Maximum drawdown"]


# --- Data and computation -----------------------------------------------------
@st.cache_data(ttl=24 * 3600, show_spinner="Downloading prices from Yahoo Finance and rates from FRED...")
def load_data() -> s.MarketData:
    return s.prepare_data(s.download_prices(), s.download_tbill())


@st.cache_data(show_spinner="Running the backtest...", max_entries=64)
def compute(_data: s.MarketData, settings: s.Settings) -> s.Result:
    return s.run_strategy(_data, settings)


# --- Formatting ---------------------------------------------------------------
def fmt(row: str, value: float) -> str:
    if pd.isna(value):
        return "–"
    if abs(value) < 1e-8:
        value = 0.0
    return f"{value:.2%}" if row in PERCENT_ROWS else f"{value:.2f}"


def strategy_label(settings: s.Settings) -> str:
    if settings.method != s.FIXED:
        return settings.method
    label = f"{settings.value_weight:.0%} VLUE / {1 - settings.value_weight:.0%} MTUM"
    return label + " + trend filter" if settings.trend_filter else label


def is_base_case(settings: s.Settings) -> bool:
    return settings == s.Settings()


# --- Sidebar: the assumptions -------------------------------------------------
# Widgets take their defaults from DEFAULTS. "Reset" gives every widget a new key,
# which makes Streamlit draw it again with its default value.
st.session_state.setdefault("form_version", 0)


def key(name: str) -> str:
    return f"{name}_{st.session_state.form_version}"


def reset() -> None:
    st.session_state.form_version += 1


def section(title: str) -> None:
    st.markdown(f'<div class="side-label">{title}</div>', unsafe_allow_html=True)


def allocation_bar(value_weight: int) -> None:
    """Proportional bar showing the VLUE / MTUM split."""
    def part(name: str, weight: int, color: str) -> str:
        text = f"{name} {weight}%" if weight >= 18 else ""
        return f'<div style="width:{weight}%;background:{color}">{text}</div>'
    st.markdown(
        '<div class="split">'
        + part(s.VALUE, value_weight, charts.COLORS[s.VALUE])
        + part(s.MOMENTUM, 100 - value_weight, charts.COLORS[s.MOMENTUM])
        + "</div>",
        unsafe_allow_html=True,
    )


METHOD_LABELS = {s.FIXED: "Fixed", s.MAX_SHARPE: "Max Sharpe", s.MIN_VARIANCE: "Min variance"}
COST_OPTIONS = [0, 5, 10, 25, 50]

with st.sidebar:
    st.image("assets/nova_sbe_white.png", width=150)

    section("Portfolio")
    method = st.segmented_control(
        "Allocation rule", s.METHODS, default=DEFAULTS["method"], required=True,
        format_func=METHOD_LABELS.get, key=key("method"), width="stretch",
        help="Fixed is the strategy in the prospectus. Max Sharpe and Min variance choose the VLUE "
             "weight at each rebalancing date from the previous 36 months only.",
    )
    if method == s.FIXED:
        value_weight = st.slider("VLUE weight", 0, 100, DEFAULTS["value_weight"], step=5, format="%d%%",
                                 key=key("value_weight"))
        allocation_bar(value_weight)
    else:
        value_weight = DEFAULTS["value_weight"]
        st.caption("Weights are re-estimated at each rebalancing date.")
    trend_filter = st.toggle(
        "Trend filter", DEFAULTS["trend_filter"], key=key("trend_filter"), disabled=method != s.FIXED,
        help="Faber (2007): hold each ETF only while its month-end price is above its "
             "10-month moving average, otherwise hold T-bills. Fixed weights only.",
    )

    section("Trading")
    rebalancing = st.pills(
        "Rebalancing", list(s.REBALANCING), default=DEFAULTS["rebalancing"], required=True,
        key=key("rebalancing"),
        help="Holdings are traded back to their target weights at these month-ends. "
             "In between, weights drift with prices.",
    )
    cost_bp = st.pills(
        "Transaction cost", COST_OPTIONS, default=DEFAULTS["cost_bp"], required=True,
        format_func=lambda bp: f"{bp} bp", key=key("cost_bp"),
        help="Cost per unit of turnover, in basis points. Also charged on the initial purchase, "
             "for the strategy and for SPY.",
    )

    section("Sample")
    period = st.select_slider(
        "Sample period", options=MONTH_ENDS, value=DEFAULTS["period"], key=key("period"),
        format_func=lambda d: d.strftime("%b %Y"), label_visibility="collapsed",
        help="The portfolio is bought at the end of the first month shown; the first return is the month after.",
    )

    st.write("")
    st.button("Reset to base case", on_click=reset, width="stretch")
    st.caption("Base case: 50/50, quarterly, 10 bp, Feb 2014 – Dec 2025, as in the prospectus.")

    section(GROUP)
    st.markdown(
        '<div class="team">'
        + "<br>".join(f"{name} <span>{number}</span>" for name, number in TEAM)
        + "</div>",
        unsafe_allow_html=True,
    )

start, end = (pd.Timestamp(d) for d in period)
settings = s.Settings(
    method=method,
    value_weight=value_weight / 100,
    rebalancing=rebalancing,
    cost_bp=float(cost_bp),
    trend_filter=trend_filter and method == s.FIXED,
    start=start,
    end=end,
)

# --- Header -------------------------------------------------------------------
st.markdown(f'<div class="overline">Nova SBE · {COURSE} · {GROUP}</div>', unsafe_allow_html=True)
st.title("Value & Momentum")
st.caption(
    "A long-only portfolio of two US factor ETFs, VLUE (value) and MTUM (momentum), "
    "compared with the S&P 500 (SPY). Monthly data, returns net of transaction costs."
)

if len(MONTH_ENDS[MONTH_ENDS.index(start):MONTH_ENDS.index(end)]) < MIN_MONTHS:
    st.warning(f"Choose a sample period of at least {MIN_MONTHS} months.")
    st.stop()

try:
    data = load_data()
except Exception:
    st.error("The market data could not be downloaded from Yahoo Finance or FRED. "
             "Please refresh the page in a minute.")
    st.stop()

result = compute(data, settings)
label = strategy_label(settings)
stats = result.statistics
strategy_stats, spy_stats = stats[s.STRATEGY], stats[s.BENCHMARK]
first_month, last_month = result.returns.index[0], result.returns.index[-1]

st.markdown(
    f"**{label}** · {settings.rebalancing.lower()} rebalancing · {settings.cost_bp:.0f} bp costs · "
    f"{first_month:%b %Y} – {last_month:%b %Y} ({len(result.returns)} months)"
    + ("" if is_base_case(settings) else "  \n:gray[Differs from the base case in the prospectus.]")
)
for note in result.notes:
    st.caption(note)

# --- Headline measures ----------------------------------------------------------
def delta_pp(row: str) -> str:
    return f"{(strategy_stats[row] - spy_stats[row]) * 100:+.2f} pp vs SPY"


def delta_ratio(row: str) -> str:
    return f"{strategy_stats[row] - spy_stats[row]:+.2f} vs SPY"


top, bottom = st.columns(3), st.columns(3)
cols = list(top) + list(bottom)
cols[0].metric("Return", fmt("Annualized avg. return", strategy_stats["Annualized avg. return"]),
               delta_pp("Annualized avg. return"), border=True,
               help="Annualized average return: mean monthly log return × 12.")
cols[1].metric("Volatility", fmt("Annualized volatility", strategy_stats["Annualized volatility"]),
               delta_pp("Annualized volatility"), delta_color="inverse", border=True,
               help="Annualized volatility: standard deviation of monthly returns × √12.")
cols[2].metric("Sharpe ratio", fmt("Sharpe ratio", strategy_stats["Sharpe ratio"]),
               delta_ratio("Sharpe ratio"), border=True,
               help="Annualized excess return over T-bills divided by annualized volatility of excess returns.")
cols[3].metric("Alpha", fmt("Alpha (annualized)", strategy_stats["Alpha (annualized)"]),
               f"t-stat {strategy_stats['Alpha t-statistic']:.2f}", delta_color="off", delta_arrow="off",
               border=True,
               help="Annualized return not explained by exposure to SPY. |t| above 2 is roughly significant at 5%.")
cols[4].metric("Beta", fmt("Beta", strategy_stats["Beta"]), "vs SPY",
               delta_color="off", delta_arrow="off", border=True,
               help="Sensitivity to SPY: cov / var of monthly excess returns. Not annualized.")
cols[5].metric("Info. ratio", fmt("Information ratio", strategy_stats["Information ratio"]),
               f"TE {fmt('Tracking error', strategy_stats['Tracking error'])}", delta_color="off",
               delta_arrow="off", border=True,
               help="Annualized return over SPY divided by tracking error (volatility of that difference).")

ahead = strategy_stats["Sharpe ratio"] > spy_stats["Sharpe ratio"]
st.write(
    f"One dollar invested at the end of {result.formation:%B %Y} grew to "
    f"**{1 + strategy_stats['Cumulative return']:.2f} USD**, against "
    f"{1 + spy_stats['Cumulative return']:.2f} USD in SPY. "
    f"Per unit of risk the strategy did {'better' if ahead else 'worse'} than the market "
    f"(Sharpe {strategy_stats['Sharpe ratio']:.2f} vs {spy_stats['Sharpe ratio']:.2f}), "
    f"and its alpha of {strategy_stats['Alpha (annualized)']:.2%} per year "
    f"{'is' if abs(strategy_stats['Alpha t-statistic']) >= 2 else 'is not'} statistically different from zero."
)

# --- Tabs -----------------------------------------------------------------------
performance, risk, holdings, calendar, method_tab = st.tabs(
    ["Performance", "Risk", "Holdings", "Calendar years", "Methodology"]
)

with performance:
    controls = st.columns([1.3, 1, 3])
    show_components = controls[0].toggle("Show VLUE and MTUM")
    log_scale = controls[1].toggle("Log scale")
    st.plotly_chart(charts.wealth_chart(result, label, show_components, log_scale), config=PLOT_CONFIG)
    st.caption(f"Growth of 1 USD invested at the end of {result.formation:%B %Y}, net of costs. "
               "SPY, VLUE and MTUM are bought once with the same entry cost and held.")

    st.subheader("Performance measures")
    table = pd.DataFrame(
        {(label if c == s.STRATEGY else c): [fmt(r, stats.loc[r, c]) for r in TABLE_ROWS] for c in stats.columns},
        index=TABLE_ROWS,
    )
    st.dataframe(table, width="stretch", height=(len(TABLE_ROWS) + 1) * 35 + 3)
    st.caption(
        "Monthly log returns. Means are annualized ×12, volatilities ×√12. Sharpe ratio and alpha use the "
        "3-month T-bill rate (FRED TB3MS, lagged one month). Beta is not annualized. Alpha, beta and the "
        "information ratio are measured against SPY."
    )

with risk:
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Drawdown from previous peak")
        st.plotly_chart(charts.drawdown_chart(result, label), config=PLOT_CONFIG)
        st.caption(f"Maximum drawdown: {fmt('Maximum drawdown', strategy_stats['Maximum drawdown'])} "
                   f"for the strategy, {fmt('Maximum drawdown', spy_stats['Maximum drawdown'])} for SPY. "
                   "Measured on month-end values.")
    with right:
        st.subheader("Rolling 36-month Sharpe ratio")
        if len(result.returns) > 36:
            st.plotly_chart(charts.rolling_sharpe_chart(result, label), config=PLOT_CONFIG)
            st.caption("Each point uses the previous 36 months only.")
        else:
            st.info("The sample is too short for a 36-month window.")

with holdings:
    backtest = result.backtest
    years = len(backtest) / s.PERIODS_PER_YEAR
    rebalances = backtest[backtest["Rebalanced"]]
    trading = st.columns(4)
    trading[0].metric("Rebalancing dates", f"{len(rebalances)}", border=True)
    trading[1].metric("Avg. turnover per rebalancing",
                      f"{rebalances['Turnover'].mean():.2%}" if len(rebalances) else "–", border=True)
    trading[2].metric("Total trading cost", f"{backtest['Cost'].sum():.2%}", border=True,
                      help="Sum of monthly costs, including the initial purchase.")
    trading[3].metric("Cost per year", f"{backtest['Cost'].sum() / years:.3%}", border=True)

    st.subheader("Weights at month-end, before trading")
    st.plotly_chart(charts.weights_chart(result), config=PLOT_CONFIG)
    if settings.trend_filter:
        st.caption("A weight of 0% means that sleeve is in T-bills. The two weights add up to less than 100% "
                   "whenever a sleeve is in cash.")
    elif settings.method == s.FIXED:
        st.caption("Dotted lines show the target weights. Between rebalancing dates the weights drift with prices.")
    else:
        st.caption("The target VLUE weight is re-estimated at every rebalancing date from the previous 36 months.")

    st.subheader("Turnover")
    st.plotly_chart(charts.turnover_chart(result), config=PLOT_CONFIG)
    st.caption("Sum of absolute weight changes at each trade. The first bar includes the initial purchase.")

with calendar:
    yearly = s.calendar_year_returns(result.returns)
    st.plotly_chart(charts.calendar_chart(yearly, label), config=PLOT_CONFIG)
    beat = int((yearly[s.STRATEGY] > yearly[s.BENCHMARK]).sum())
    st.caption(f"The strategy beat SPY in {beat} of {len(yearly)} calendar years. "
               "The first and last years may be partial.")
    year_table = pd.DataFrame({
        label: yearly[s.STRATEGY].map("{:.1%}".format),
        s.BENCHMARK: yearly[s.BENCHMARK].map("{:.1%}".format),
        "Difference": (yearly[s.STRATEGY] - yearly[s.BENCHMARK]).map("{:+.1%}".format),
    })
    year_table.index = year_table.index.astype(str)
    st.dataframe(year_table, width="stretch")

with method_tab:
    st.markdown(
        f"""
**Data.** Daily prices adjusted for splits and dividends from Yahoo Finance (`yfinance`, `auto_adjust=True`),
converted to month-end prices. The risk-free rate is the 3-month Treasury bill rate (TB3MS) from FRED.
Both are downloaded when the app starts; no data files are stored.

**Timing.** Returns are monthly log returns. The portfolio is bought at the month-end close shown as the
start of the sample. The T-bill rate for month *t* is the value published for month *t−1*, and the trend
signal used during month *t* is the signal at the end of month *t−1*, so no decision uses information that
was not yet available.

**Portfolio.** Each holding grows with its own return and the weights drift between rebalancing dates. At
each rebalancing month-end the portfolio is traded back to its targets, with a cost of the chosen basis points
per unit of turnover (the sum of absolute weight changes). There is no trade on the last date of the sample.
Optimized weights are found by a grid search over the VLUE weight (0% to 100% in 0.1% steps) on the previous
36 monthly returns: no short selling and no leverage.

**Measures.** Average return is the mean monthly log return × 12, volatility the monthly standard deviation
× √12. The Sharpe ratio divides the annualized mean excess return by its annualized volatility. Beta is
cov / var of monthly excess returns against SPY and is not annualized. Alpha is the mean excess return not
explained by beta, × 12. The information ratio divides the annualized return over SPY by the tracking error.

**Limitations.** Twelve years of data, no 2008-style bear market, and only one historical path. VLUE changed
its index in 2015. Both ETFs are long-only US equity funds, so they cannot diversify away market risk.
Past performance does not predict future returns.

**Source.** Every calculation follows the group notebook `{NOTEBOOK_NAME}`; the repository includes a test
that checks the app reproduces the notebook's tables. Code: [{GITHUB_URL}]({GITHUB_URL})
        """
    )
