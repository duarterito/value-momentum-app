"""Plotly figures for the app. One restrained style shared by every chart."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

import strategy as s

COLORS = {
    s.STRATEGY: "#2F6FDB",   # blue: the strategy
    s.BENCHMARK: "#98A1AD",  # grey: the benchmark
    s.VALUE: "#93C0F2",      # light blue
    s.MOMENTUM: "#1E3A8A",   # navy
}
STRATEGY_FILL = "rgba(47, 111, 219, {a})"
TEXT = "#5B6573"
GRID = "rgba(15, 27, 45, 0.06)"
AXIS = "rgba(15, 27, 45, 0.12)"
FONT = "Inter, -apple-system, Segoe UI, Roboto, sans-serif"


def _style(fig: go.Figure, y_format: str | None = None, height: int = 400, log: bool = False) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=36, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12, color=TEXT),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="rgba(255,255,255,0.95)", bordercolor=AXIS, font=dict(family=FONT, size=12)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
        dragmode="zoom",                                  # drag a box to zoom, double-click to reset
        modebar=dict(bgcolor="rgba(0,0,0,0)", color="#98A1AD", activecolor="#2F6FDB"),
    )
    for trace in fig.data:                                # a little air between legend entries
        if trace.name and trace.showlegend is not False and not trace.name.endswith(" "):
            trace.name = trace.name + " "
    fig.update_xaxes(showgrid=False, showline=False, ticks="")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickformat=y_format,
                     type="log" if log else "linear")
    return fig


def _line(x, y, name, color, width=1.6, dash=None, hover_format=".2f"):
    return go.Scatter(x=x, y=y, name=name, mode="lines",
                      line=dict(color=color, width=width, dash=dash),
                      hovertemplate=f"%{{y:{hover_format}}}<extra>{name}</extra>")


def wealth_chart(result: s.Result, label: str, show_components: bool, log: bool) -> go.Figure:
    columns = [s.STRATEGY, s.BENCHMARK] + ([s.VALUE, s.MOMENTUM] if show_components else [])
    fig = go.Figure()
    wealth = {c: s.wealth_index(result.returns[c], result.formation) for c in columns}
    low = min(w.min() for w in wealth.values())
    floor = low * 0.92 if not log else low
    for column in reversed(columns):            # draw the strategy last, on top
        name = label if column == s.STRATEGY else column
        if column == s.STRATEGY and not log:
            fig.add_trace(go.Scatter(x=wealth[column].index, y=[floor] * len(wealth[column]), mode="lines",
                                     line=dict(width=0), hoverinfo="skip", showlegend=False))
            trace = _line(wealth[column].index, wealth[column], name, COLORS[column], 2.4)
            trace.update(fill="tonexty", fillgradient=dict(
                type="vertical", colorscale=[[0, STRATEGY_FILL.format(a=0)], [1, STRATEGY_FILL.format(a=0.22)]]))
            fig.add_trace(trace)
        else:
            fig.add_trace(_line(wealth[column].index, wealth[column], name, COLORS[column],
                                2.4 if column == s.STRATEGY else 1.5))
    fig.update_layout(legend=dict(traceorder="reversed"))
    if not log:
        fig.update_yaxes(range=[floor, max(w.max() for w in wealth.values()) * 1.04])
    return _style(fig, y_format=".2f", log=log, height=420)


def drawdown_chart(result: s.Result, label: str) -> go.Figure:
    fig = go.Figure()
    for column in [s.BENCHMARK, s.STRATEGY]:
        drawdown = -s.drawdown_series(result.returns[column], result.formation)
        name = label if column == s.STRATEGY else column
        fig.add_trace(_line(drawdown.index, drawdown, name, COLORS[column],
                            2.0 if column == s.STRATEGY else 1.4, hover_format=".1%"))
    fig.update_layout(legend=dict(traceorder="reversed"))
    return _style(fig, y_format=".0%", height=340)


def rolling_sharpe_chart(result: s.Result, label: str, window: int = 36) -> go.Figure:
    fig = go.Figure()
    for column in [s.BENCHMARK, s.STRATEGY]:
        series = s.rolling_sharpe(result.returns[column], result.risk_free, window).dropna()
        name = label if column == s.STRATEGY else column
        fig.add_trace(_line(series.index, series, name, COLORS[column],
                            2.0 if column == s.STRATEGY else 1.4))
    fig.add_hline(y=0, line=dict(color=AXIS, width=1))
    fig.update_layout(legend=dict(traceorder="reversed"))
    return _style(fig, y_format=".1f", height=340)


def weights_chart(result: s.Result) -> go.Figure:
    """Weight of each ETF at month-end, before any trade."""
    backtest = result.backtest
    fig = go.Figure()
    for asset in s.ASSETS:
        fig.add_trace(_line(backtest.index, backtest["Weight before trade " + asset], asset,
                            COLORS[asset], 1.8, hover_format=".1%"))
    settings = result.settings
    if settings.method == s.FIXED and not settings.trend_filter:
        fig.add_hline(y=settings.value_weight, line=dict(color=COLORS[s.VALUE], width=1, dash="dot"))
        if abs(settings.value_weight - 0.5) > 1e-9:
            fig.add_hline(y=1 - settings.value_weight, line=dict(color=COLORS[s.MOMENTUM], width=1, dash="dot"))
    fig.update_yaxes(range=[-0.03, 1.03])
    return _style(fig, y_format=".0%", height=340)


def turnover_chart(result: s.Result) -> go.Figure:
    traded = result.backtest.loc[result.backtest["Turnover"] > 0, "Turnover"]
    fig = go.Figure(go.Bar(x=traded.index, y=traded, marker_color=COLORS[s.STRATEGY],
                           hovertemplate="%{y:.2%}<extra>Turnover</extra>"))
    return _style(fig, y_format=".0%", height=260)


def calendar_chart(yearly: pd.DataFrame, label: str) -> go.Figure:
    fig = go.Figure()
    for column in [s.STRATEGY, s.BENCHMARK]:
        name = label if column == s.STRATEGY else column
        fig.add_trace(go.Bar(x=yearly.index.astype(str), y=yearly[column], name=name,
                             marker_color=COLORS[column],
                             hovertemplate=f"%{{y:.1%}}<extra>{name}</extra>"))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.05)
    fig.add_hline(y=0, line=dict(color=AXIS, width=1))
    return _style(fig, y_format=".0%", height=360)


def monte_carlo_chart(paths, initial: float, label: str) -> go.Figure:
    """Fan chart of simulated wealth for the strategy, with SPY's median for reference."""
    import numpy as np

    months = paths.shape[1]
    years = np.arange(months + 1) / s.PERIODS_PER_YEAR
    start = np.full((paths.shape[0], 1), initial)
    strategy = np.hstack([start, paths[:, :, 0]])
    spy = np.hstack([start, paths[:, :, 1]])
    band = lambda p: np.percentile(strategy, p, axis=0)

    fig = go.Figure()
    for low, high, alpha, name in [(5, 95, 0.12, "5th–95th percentile"), (25, 75, 0.24, "25th–75th percentile")]:
        fig.add_trace(go.Scatter(x=years, y=band(low), mode="lines", line=dict(width=0),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=years, y=band(high), mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=STRATEGY_FILL.format(a=alpha), name=name, hoverinfo="skip"))
    fig.add_trace(_line(years, band(50), f"{label} median", COLORS[s.STRATEGY], 2.4, hover_format=",.0f"))
    fig.add_trace(_line(years, np.percentile(spy, 50, axis=0), "SPY median", COLORS[s.BENCHMARK], 1.5,
                        dash="dot", hover_format=",.0f"))
    fig.update_xaxes(title_text="Years", ticksuffix="")
    return _style(fig, y_format=",.0f", height=380)
