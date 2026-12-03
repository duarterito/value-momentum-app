"""The app must reproduce the notebook. Expected values are copied from the
outputs of value_momentum_backtest.ipynb and compared at the precision the
notebook prints them. Needs an internet connection (Yahoo Finance and FRED).

Run with:  python -m pytest -q
"""

import pandas as pd
import pytest

import strategy as s


@pytest.fixture(scope="module")
def data():
    return s.prepare_data(s.download_prices(), s.download_tbill())


def pct(x):
    return f"{x:.2%}"


def ratio(x):
    return f"{x:.2f}"


def check_column(stats, expected):
    for row, value in expected.items():
        formatter = ratio if row in ("Sharpe ratio", "Beta", "Information ratio", "Alpha t-statistic") else pct
        assert formatter(stats[row]) == value, f"{row}: {formatter(stats[row])} != {value}"


def test_sample(data):
    result = s.run_strategy(data, s.Settings())
    assert len(result.returns) == 143
    assert result.returns.index[0] == pd.Timestamp("2014-02-28")
    assert result.returns.index[-1] == pd.Timestamp("2025-12-31")
    assert result.backtest["Rebalanced"].sum() == 47


def test_base_case_matches_section_6(data):
    stats = s.run_strategy(data, s.Settings()).statistics
    check_column(stats[s.STRATEGY], {
        "Annualized avg. log return": "11.74%", "CAGR": "12.45%", "Annualized volatility": "15.05%",
        "Sharpe ratio": "0.66", "Alpha (annualized)": "-1.20%", "Alpha t-statistic": "-0.94",
        "Beta": "1.00", "Tracking error": "4.30%", "Information ratio": "-0.29",
        "Maximum drawdown": "25.15%",
    })
    check_column(stats[s.BENCHMARK], {
        "Annualized avg. log return": "12.98%", "CAGR": "13.86%", "Annualized volatility": "14.48%",
        "Sharpe ratio": "0.77", "Maximum drawdown": "23.93%",
    })
    check_column(stats[s.VALUE], {"Annualized avg. log return": "9.75%", "Sharpe ratio": "0.47",
                                  "Alpha (annualized)": "-3.76%", "Beta": "1.05"})
    check_column(stats[s.MOMENTUM], {"Annualized avg. log return": "13.36%", "Sharpe ratio": "0.74",
                                     "Alpha (annualized)": "0.98%", "Beta": "0.95"})


def test_optimized_weights_match_section_7(data):
    result = s.run_strategy(data, s.Settings(method=s.MAX_SHARPE))
    weights = result.weights
    assert result.formation == pd.Timestamp("2016-06-30")
    assert len(weights) == 38
    assert (weights[s.MAX_SHARPE] == 0).sum() == 30
    assert f"{weights[s.MAX_SHARPE].mean():.1%}" == "12.6%"
    assert f"{weights[s.MIN_VARIANCE].mean():.1%}" == "29.3%"
    assert f"{weights[s.MIN_VARIANCE].max():.1%}" == "56.9%"


@pytest.mark.parametrize("method, expected", [
    (s.MAX_SHARPE, {"Annualized avg. log return": "11.85%", "Sharpe ratio": "0.58",
                    "Alpha (annualized)": "-1.82%", "Beta": "0.97", "Information ratio": "-0.29",
                    "Maximum drawdown": "32.62%"}),
    (s.MIN_VARIANCE, {"Annualized avg. log return": "12.70%", "Sharpe ratio": "0.64",
                      "Alpha (annualized)": "-1.26%", "Beta": "0.99", "Information ratio": "-0.23",
                      "Maximum drawdown": "30.08%"}),
])
def test_optimized_backtests_match_section_7(data, method, expected):
    stats = s.run_strategy(data, s.Settings(method=method)).statistics
    check_column(stats[s.STRATEGY], expected)
    check_column(stats[s.BENCHMARK], {"Annualized avg. log return": "14.05%", "Sharpe ratio": "0.77"})


def test_fixed_50_50_on_common_period(data):
    settings = s.Settings(start=pd.Timestamp("2016-06-30"))
    check_column(s.run_strategy(data, settings).statistics[s.STRATEGY],
                 {"Annualized avg. log return": "12.56%", "Sharpe ratio": "0.65", "Alpha (annualized)": "-1.52%"})


def test_trend_filter_matches_section_8(data):
    result = s.run_strategy(data, s.Settings(trend_filter=True))
    check_column(result.statistics[s.STRATEGY], {
        "Annualized avg. log return": "7.79%", "CAGR": "8.11%", "Annualized volatility": "10.29%",
        "Sharpe ratio": "0.58", "Alpha (annualized)": "0.42%", "Beta": "0.50",
        "Information ratio": "-0.50", "Maximum drawdown": "23.40%",
    })
    assert f"{result.backtest['Cost'].sum():.2%}" == "2.26%"


@pytest.mark.parametrize("cost_bp, fixed, trend, max_sharpe, min_variance", [
    (0, "0.66", "0.60", "0.58", "0.65"),
    (25, "0.66", "0.55", "0.57", "0.64"),
    (50, "0.66", "0.50", "0.56", "0.63"),
])
def test_cost_sensitivity_matches_section_10_1(data, cost_bp, fixed, trend, max_sharpe, min_variance):
    def sharpe(**kwargs):
        stats = s.run_strategy(data, s.Settings(cost_bp=cost_bp, **kwargs)).statistics
        return ratio(stats.loc["Sharpe ratio", s.STRATEGY])

    assert sharpe() == fixed
    assert sharpe(trend_filter=True) == trend
    assert sharpe(method=s.MAX_SHARPE) == max_sharpe
    assert sharpe(method=s.MIN_VARIANCE) == min_variance


@pytest.mark.parametrize("rebalancing, cagr, final_vlue", [
    ("Monthly", "12.44%", "50.6%"),
    ("Semi-annual", "12.49%", "53.9%"),
    ("Annual", "12.47%", "52.1%"),
    ("Never", "12.47%", "39.4%"),
])
def test_rebalancing_matches_section_10_2(data, rebalancing, cagr, final_vlue):
    result = s.run_strategy(data, s.Settings(rebalancing=rebalancing))
    assert pct(result.statistics.loc["CAGR", s.STRATEGY]) == cagr
    assert f"{result.backtest['Weight before trade ' + s.VALUE].iloc[-1]:.1%}" == final_vlue


def test_worst_drawdown_matches_section_6_3(data):
    result = s.run_strategy(data, s.Settings())
    episode = s.worst_drawdown(result.returns[s.STRATEGY], result.formation)
    assert f"{episode['Maximum drawdown']:.1%}" == "25.2%"
    assert f"{episode['Peak']:%b %Y}" == "Dec 2021"
    assert f"{episode['Trough']:%b %Y}" == "Sep 2022"
    assert f"{episode['Recovered']:%b %Y}" == "Feb 2024"
    assert episode["Months underwater"] == 26
    spy = s.worst_drawdown(result.returns[s.BENCHMARK], result.formation)
    assert f"{spy['Recovered']:%b %Y}" == "Dec 2023" and spy["Months underwater"] == 24


def test_correlations_match_section_4_4(data):
    result = s.run_strategy(data, s.Settings())
    raw, residual = s.factor_correlations(data, result.returns.index)
    assert f"{raw:+.2f}" == "+0.73"
    assert f"{residual:+.2f}" == "-0.32"


@pytest.mark.parametrize("cautious, expected", [
    (False, {"Worst 5% (5th percentile)": ("146,352", "170,51"), "Median": ("320,754", "364,397"),
             "Best 5% (95th percentile)": ("702,288", "776,549"),
             "Probability of losing money": ("0.7%", "0.2%"),
             "Probability of a drawdown > 25%": ("33.9%", "23.0%"), "ends above": "18.8%"}),
    (True, {"Worst 5% (5th percentile)": ("89,076", "97,551"), "Median": ("195,223", "208,468"),
            "Best 5% (95th percentile)": ("427,439", "444,257"),
            "Probability of losing money": ("8.2%", "5.5%"),
            "Probability of a drawdown > 25%": ("59.1%", "50.5%"), "ends above": "32.8%"}),
])
def test_monte_carlo_matches_section_9(data, cautious, expected):
    result = s.run_strategy(data, s.Settings())
    summary, _ = s.monte_carlo(result, cautious=cautious)
    for row, (ours, spy) in ((r, v) for r, v in expected.items() if r != "ends above"):
        fmt = (lambda x: f"{x:,.0f}") if "percentile" in row or row == "Median" else (lambda x: f"{x:.1%}")
        assert fmt(summary.loc[row, s.STRATEGY]) == ours, row
        assert fmt(summary.loc[row, s.BENCHMARK]).startswith(spy), row
    assert f"{summary.loc['Probability strategy ends above SPY', s.STRATEGY]:.1%}" == expected["ends above"]


def test_confidence_intervals_match_section_10_5(data):
    result = s.run_strategy(data, s.Settings())
    r, rf = result.returns, result.risk_free
    gap = s.difference_interval(r[s.STRATEGY] - r[s.BENCHMARK])
    assert [pct(gap[k]) for k in ("Estimate", "Standard error", "Lower", "Upper")] == \
        ["-1.24%", "1.25%", "-3.70%", "1.22%"]
    assert ratio(gap["t-statistic"]) == "-0.99"
    vlue = s.difference_interval(r[s.VALUE] - r[s.BENCHMARK])
    assert [pct(vlue["Lower"]), pct(vlue["Upper"])] == ["-7.49%", "1.03%"]

    trend = s.run_strategy(data, s.Settings(trend_filter=True)).returns
    gap_trend = s.difference_interval(trend[s.STRATEGY] - trend[s.BENCHMARK])
    assert [pct(gap_trend["Estimate"]), pct(gap_trend["Lower"]), pct(gap_trend["Upper"])] == \
        ["-5.18%", "-11.11%", "0.75%"]

    alpha = s.alpha_interval(r[s.STRATEGY], r[s.BENCHMARK], rf)
    assert [pct(alpha[k]) for k in ("Estimate", "Standard error", "Lower", "Upper")] == \
        ["-1.20%", "1.28%", "-3.73%", "1.33%"]
    alpha_vlue = s.alpha_interval(r[s.VALUE], r[s.BENCHMARK], rf)
    assert [pct(alpha_vlue["Lower"]), pct(alpha_vlue["Upper"])] == ["-8.13%", "0.60%"]

    raw, residual = s.factor_correlations(data, r.index)
    assert [ratio(x) for x in s.correlation_interval(raw, len(r))] == ["0.64", "0.80"]
    assert [ratio(x) for x in s.correlation_interval(residual, len(r))] == ["-0.46", "-0.16"]
