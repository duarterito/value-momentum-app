"""Each assumption in the app must change the backtest in exactly the way its label says.

These tests check the mechanics of every control, independently of the notebook's
published numbers (those are in test_notebook_consistency.py).
"""

import numpy as np
import pandas as pd
import pytest

import strategy as s


@pytest.fixture(scope="module")
def data():
    return s.prepare_data(s.download_prices(), s.download_tbill())


# --- Allocation --------------------------------------------------------------
@pytest.mark.parametrize("weight", [0.0, 0.25, 0.5, 0.8, 1.0])
def test_fixed_weight_sets_the_initial_split(data, weight):
    result = s.run_strategy(data, s.Settings(value_weight=weight, rebalancing="Never", cost_bp=0))
    first = result.returns.index[0]
    r = data.returns.loc[first, s.ASSETS]
    expected = weight * np.exp(r[s.VALUE]) / (weight * np.exp(r[s.VALUE]) + (1 - weight) * np.exp(r[s.MOMENTUM]))
    assert result.backtest.loc[first, "Weight before trade " + s.VALUE] == pytest.approx(expected)


@pytest.mark.parametrize("weight, ticker", [(1.0, s.VALUE), (0.0, s.MOMENTUM)])
def test_corner_weights_equal_holding_one_etf(data, weight, ticker):
    result = s.run_strategy(data, s.Settings(value_weight=weight))
    assert np.allclose(result.returns[s.STRATEGY], result.returns[ticker])


@pytest.mark.parametrize("weight", [0.3, 0.7])
def test_weights_return_to_target_after_each_rebalancing(data, weight):
    result = s.run_strategy(data, s.Settings(value_weight=weight, cost_bp=0))
    backtest = result.backtest
    for date in backtest.index[backtest["Rebalanced"]]:
        nxt = backtest.index[backtest.index.get_loc(date) + 1]
        r = data.returns.loc[nxt, s.ASSETS]
        drift = weight * np.exp(r[s.VALUE]) / (weight * np.exp(r[s.VALUE]) + (1 - weight) * np.exp(r[s.MOMENTUM]))
        assert backtest.loc[nxt, "Weight before trade " + s.VALUE] == pytest.approx(drift)


# --- Rebalancing -------------------------------------------------------------
@pytest.mark.parametrize("rebalancing, count", [
    ("Monthly", 142), ("Quarterly", 47), ("Semi-annual", 23), ("Annual", 11), ("Never", 0),
])
def test_rebalancing_dates(data, rebalancing, count):
    backtest = s.run_strategy(data, s.Settings(rebalancing=rebalancing)).backtest
    assert backtest["Rebalanced"].sum() == count
    months = s.REBALANCING[rebalancing]
    assert all(d.month in months for d in backtest.index[backtest["Rebalanced"]])
    assert not backtest["Rebalanced"].iloc[-1]                       # never on the last date
    assert (backtest.loc[~backtest["Rebalanced"], "Turnover"].iloc[1:] == 0).all()


# --- Transaction costs -------------------------------------------------------
@pytest.mark.parametrize("cost_bp", [0, 5, 10, 25, 50])
def test_cost_is_bp_times_turnover(data, cost_bp):
    backtest = s.run_strategy(data, s.Settings(cost_bp=cost_bp)).backtest
    assert np.allclose(backtest["Cost"], cost_bp / 10_000 * backtest["Turnover"])
    assert np.allclose(backtest["Net return"], backtest["Gross return"] - backtest["Cost"])


def test_costs_only_lower_returns(data):
    cheap = s.run_strategy(data, s.Settings(cost_bp=0)).returns
    dear = s.run_strategy(data, s.Settings(cost_bp=50)).returns
    assert (dear[s.STRATEGY] <= cheap[s.STRATEGY] + 1e-15).all()
    assert dear[s.BENCHMARK].iloc[0] == pytest.approx(cheap[s.BENCHMARK].iloc[0] - 0.005)   # SPY entry cost


# --- Sample period -----------------------------------------------------------
def test_sample_period(data):
    settings = s.Settings(start=pd.Timestamp("2017-06-30"), end=pd.Timestamp("2022-12-31"))
    result = s.run_strategy(data, settings)
    assert result.formation == pd.Timestamp("2017-06-30")
    assert result.returns.index[0] == pd.Timestamp("2017-07-31")
    assert result.returns.index[-1] == pd.Timestamp("2022-12-31")
    assert len(result.returns) == 66
    assert s.wealth_index(result.returns[s.STRATEGY], result.formation).iloc[0] == 1.0


# --- Trend filter ------------------------------------------------------------
def test_trend_positions_use_last_months_signal(data):
    result = s.run_strategy(data, s.Settings(trend_filter=True))
    signal = s.trend_signal(data.prices).shift(1).loc[result.returns.index]
    for asset in s.ASSETS:
        assert (result.backtest["In " + asset] == signal[asset]).all()


@pytest.mark.parametrize("window", [6, 10, 12])
def test_moving_average_window(data, window):
    result = s.run_strategy(data, s.Settings(trend_filter=True, moving_average_window=window))
    assert result.formation == max(s.EVALUATION_START, s.first_signal_date(data, window))
    signal = s.trend_signal(data.prices, window).shift(1).loc[result.returns.index]
    assert (result.backtest["In " + s.VALUE] == signal[s.VALUE]).all()


def test_cash_sleeve_earns_the_risk_free_rate(data):
    result = s.run_strategy(data, s.Settings(trend_filter=True, cost_bp=0))
    out = ~result.backtest["In " + s.VALUE] & ~result.backtest["In " + s.MOMENTUM]
    assert out.any()
    assert np.allclose(result.backtest.loc[out, "Gross return"], result.risk_free[out])


# --- Optimized weights -------------------------------------------------------
@pytest.mark.parametrize("window", [24, 36, 60])
def test_estimation_window(data, window):
    result = s.run_strategy(data, s.Settings(method=s.MIN_VARIANCE, estimation_window=window))
    first = result.weights.index[0]
    used = data.returns.loc[:first].iloc[-window:]
    assert len(data.returns.loc[:first]) >= window
    expected = s.optimal_weights(used[s.ASSETS], data.risk_free.loc[used.index])[1]
    assert result.weights.loc[first, s.MIN_VARIANCE] == expected
    assert result.formation == first


def test_optimizer_ignores_future_data(data):
    result = s.run_strategy(data, s.Settings(method=s.MAX_SHARPE))
    date = result.weights.index[len(result.weights) // 2]
    scrambled = data.returns.copy()
    future = scrambled.index > date
    scrambled.loc[future] = np.random.default_rng(1).normal(0, 0.1, size=scrambled.loc[future].shape)
    window = scrambled.loc[:date, s.ASSETS].iloc[-s.ESTIMATION_WINDOW:]
    assert s.optimal_weights(window, data.risk_free.loc[window.index]) == tuple(result.weights.loc[date])


def test_vectorized_optimizer_matches_notebook_loop(data):
    def notebook_loop(window_returns, window_rf):
        best_sharpe, max_w, lowest_var, min_w = -np.inf, None, np.inf, None
        for w in s.WEIGHT_GRID:
            portfolio = w * window_returns[s.VALUE] + (1 - w) * window_returns[s.MOMENTUM]
            excess = portfolio - window_rf
            sharpe, variance = excess.mean() / excess.std(), portfolio.var()
            if sharpe > best_sharpe:
                best_sharpe, max_w = sharpe, w
            if variance < lowest_var:
                lowest_var, min_w = variance, w
        return max_w, min_w

    for date in data.returns.index[35::6]:
        window = data.returns.loc[:date, s.ASSETS].iloc[-36:]
        rf = data.risk_free.loc[window.index]
        assert s.optimal_weights(window, rf) == notebook_loop(window, rf)
