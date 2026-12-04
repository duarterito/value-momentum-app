"""Backtest engine for the value-momentum strategy.

Every calculation here is taken from value_momentum_backtest.ipynb. The only
change is structural: the notebook's functions read global settings, these
take them as arguments, so the app can vary one assumption at a time.
No Streamlit code lives in this module.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
import yfinance as yf

# --- Universe and fixed notebook settings -----------------------------------
VALUE = "VLUE"
MOMENTUM = "MTUM"
BENCHMARK = "SPY"
TICKERS = [VALUE, MOMENTUM, BENCHMARK]
ASSETS = [VALUE, MOMENTUM]

DATA_START = "2013-04-01"           # both factor ETFs launched in April 2013
DATA_END = "2026-01-01"             # exclusive in yfinance -> includes 31 Dec 2025
EVALUATION_START = pd.Timestamp("2014-01-31")   # portfolio formed here; first return Feb 2014
EVALUATION_END = pd.Timestamp("2025-12-31")
RISK_FREE_SERIES = "TB3MS"

PERIODS_PER_YEAR = 12
ESTIMATION_WINDOW = 36              # optimization lookback, months
MOVING_AVERAGE_WINDOW = 10          # trend-filter lookback, months
WEIGHT_GRID = np.round(np.arange(0, 1.0001, 0.001), 3)

REBALANCING = {
    "Monthly": list(range(1, 13)),
    "Quarterly": [3, 6, 9, 12],
    "Semi-annual": [6, 12],
    "Annual": [12],
    "Never": [],
}

FIXED = "Fixed weights"
MAX_SHARPE = "Max Sharpe"
MIN_VARIANCE = "Min variance"
METHODS = [FIXED, MAX_SHARPE, MIN_VARIANCE]

STRATEGY = "Strategy"


# --- Data -------------------------------------------------------------------
def download_prices() -> pd.DataFrame:
    """Month-end adjusted close prices from Yahoo Finance (notebook section 3.1-3.2)."""
    # Yahoo Finance sometimes refuses a request, so try up to three times (as in the notebook)
    for attempt in range(3):
        daily = yf.download(
            TICKERS,
            start=DATA_START,
            end=DATA_END,
            interval="1d",
            auto_adjust=True,
            actions=False,
            progress=False,
            threads=False,
        )
        if not daily.empty and daily["Close"][TICKERS].notna().any().all():
            break                                  # all three tickers arrived
        time.sleep(5)
    else:
        raise RuntimeError("The Yahoo Finance download returned no data. Please reload in a minute.")
    return daily["Close"][TICKERS].resample("ME").last()


def download_tbill() -> pd.Series:
    """3-month T-bill rate (% per year) from FRED, re-dated to month-end (notebook section 3.4)."""
    url = (
        "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
        + RISK_FREE_SERIES
        + "&cosd=2013-01-01&coed=2025-12-31"
    )
    tbill = pd.read_csv(url, index_col=0, parse_dates=True)
    if tbill.empty:
        raise RuntimeError("The FRED download returned no data.")
    return tbill[RISK_FREE_SERIES].resample("ME").last()


@dataclass(frozen=True)
class MarketData:
    prices: pd.DataFrame      # month-end prices
    returns: pd.DataFrame     # monthly log returns, from May 2013
    risk_free: pd.Series      # monthly log risk-free rate, aligned with returns


def prepare_data(prices: pd.DataFrame, tbill: pd.Series) -> MarketData:
    returns = np.log(prices).diff(1).dropna()
    rf_simple = (tbill / 100 / 12).shift(1)          # last month's rate: known when the month starts
    risk_free = np.log(1 + rf_simple).reindex(returns.index)
    return MarketData(prices=prices, returns=returns, risk_free=risk_free)


# --- Performance measures (notebook section 4.2) ----------------------------
def wealth_index(returns: pd.Series, start: pd.Timestamp) -> pd.Series:
    """Growth of 1 USD, with a value of 1 on the formation date."""
    wealth = np.exp(returns.cumsum())
    return pd.concat([pd.Series(1.0, index=[start]), wealth])


def drawdown_series(returns: pd.Series, start: pd.Timestamp) -> pd.Series:
    wealth = wealth_index(returns, start)
    return (wealth.cummax() - wealth) / wealth.cummax()


def max_drawdown(returns: pd.Series) -> float:
    wealth = np.exp(returns.cumsum())
    wealth = pd.concat([pd.Series([1.0]), wealth.reset_index(drop=True)])
    high_water_mark = wealth.cummax()
    return ((high_water_mark - wealth) / high_water_mark).max()


def alpha_beta(returns, benchmark_returns, rf):
    """Annualized alpha, beta (not annualized), alpha t-statistic and residuals."""
    excess_returns = returns - rf
    benchmark_excess = benchmark_returns - rf

    beta = excess_returns.cov(benchmark_excess) / benchmark_excess.var()
    monthly_alpha = excess_returns.mean() - beta * benchmark_excess.mean()
    annual_alpha = monthly_alpha * PERIODS_PER_YEAR
    residuals = excess_returns - monthly_alpha - beta * benchmark_excess

    regression = sm.OLS(excess_returns, sm.add_constant(benchmark_excess)).fit()
    alpha_t_stat = regression.tvalues.iloc[0]
    return annual_alpha, beta, alpha_t_stat, residuals


def summary_statistics(returns, benchmark_returns, rf) -> dict:
    annual_return = returns.mean() * PERIODS_PER_YEAR
    annual_volatility = returns.std() * np.sqrt(PERIODS_PER_YEAR)
    cagr = np.exp(annual_return) - 1
    cumulative_return = np.exp(returns.sum()) - 1

    excess_returns = returns - rf
    sharpe_ratio = (excess_returns.mean() * PERIODS_PER_YEAR) / (
        excess_returns.std() * np.sqrt(PERIODS_PER_YEAR)
    )

    annual_alpha, beta, alpha_t_stat, _ = alpha_beta(returns, benchmark_returns, rf)

    active_returns = returns - benchmark_returns
    annual_active_return = active_returns.mean() * PERIODS_PER_YEAR
    tracking_error = active_returns.std() * np.sqrt(PERIODS_PER_YEAR)
    if tracking_error > 0:
        information_ratio = annual_active_return / tracking_error
    else:
        information_ratio = np.nan
        alpha_t_stat = np.nan

    return {
        "Annualized avg. log return": annual_return,
        "CAGR": cagr,
        "Cumulative return": cumulative_return,
        "Annualized volatility": annual_volatility,
        "Sharpe ratio": sharpe_ratio,
        "Alpha (annualized)": annual_alpha,
        "Alpha t-statistic": alpha_t_stat,
        "Beta": beta,
        "Tracking error": tracking_error,
        "Information ratio": information_ratio,
        "Maximum drawdown": max_drawdown(returns),
    }


# --- Backtests (notebook sections 5.1 and 8.2) -------------------------------
def run_backtest(returns, target_weights, rebalancing_months, transaction_cost, initial_weights=None):
    """Buy at the start, let weights drift, trade back to target at rebalancing month-ends.

    `initial_weights` defaults to the first row of `target_weights`, exactly as in the
    notebook. The app passes it explicitly for optimized weights, so the first purchase
    never uses a weight estimated with that month's return.
    """
    dates = returns.index
    first_date, last_date = dates[0], dates[-1]
    if initial_weights is None:
        initial_weights = target_weights.iloc[0]

    values = initial_weights * 1.0
    records = []

    for date in dates:
        start_value = values.sum()
        values = values * np.exp(returns.loc[date])
        end_value = values.sum()
        gross_return = np.log(end_value / start_value)
        drifted_weights = values / end_value

        turnover = 0.0
        if date == first_date:
            turnover = turnover + initial_weights.abs().sum()
        rebalance = (date.month in rebalancing_months) and (date != last_date)
        if rebalance:
            turnover = turnover + (target_weights.loc[date] - drifted_weights).abs().sum()

        cost = transaction_cost * turnover
        net_return = gross_return - cost
        end_value_after_cost = start_value * np.exp(net_return)

        if rebalance:
            values = end_value_after_cost * target_weights.loc[date]
        else:
            values = end_value_after_cost * drifted_weights

        record = {"Gross return": gross_return, "Turnover": turnover, "Cost": cost,
                  "Net return": net_return, "Rebalanced": rebalance}
        for asset in returns.columns:
            record["Weight before trade " + asset] = drifted_weights[asset]
        records.append(record)

    return pd.DataFrame(records, index=dates)


def trend_signal(prices: pd.DataFrame, window: int = MOVING_AVERAGE_WINDOW) -> pd.DataFrame:
    moving_average = prices[ASSETS].rolling(window).mean()
    return (prices[ASSETS] > moving_average) & moving_average.notna()


def run_trend_backtest(returns, rf, signal, rebalancing_months, transaction_cost, target_shares):
    """Two sleeves (VLUE or cash, MTUM or cash), each timed by its own trend signal."""
    dates = returns.index
    sleeve_values = target_shares * 1.0
    invested = signal.loc[signal.index < dates[0]].iloc[-1]
    entry_turnover = (target_shares * invested).sum()
    records = []

    for date in dates:
        start_value = sleeve_values.sum()
        growth = np.where(invested, np.exp(returns.loc[date]), np.exp(rf.loc[date]))
        sleeve_values = sleeve_values * growth
        end_value = sleeve_values.sum()
        gross_return = np.log(end_value / start_value)
        etf_weights_before = sleeve_values * invested / end_value

        last_date = date == dates[-1]
        if date.month in rebalancing_months and not last_date:
            new_shares = target_shares
        else:
            new_shares = sleeve_values / end_value
        new_invested = invested if last_date else signal.loc[date]

        etf_weights_after = new_shares * new_invested
        turnover = (etf_weights_after - etf_weights_before).abs().sum()
        if date == dates[0]:
            turnover = turnover + entry_turnover

        cost = transaction_cost * turnover
        net_return = gross_return - cost
        sleeve_values = new_shares * start_value * np.exp(net_return)

        record = {"Gross return": gross_return, "Turnover": turnover, "Cost": cost,
                  "Net return": net_return,
                  "Rebalanced": bool(date.month in rebalancing_months and not last_date)}
        for asset in ASSETS:
            record["In " + asset] = bool(invested[asset])
            record["Weight before trade " + asset] = etf_weights_before[asset]
        records.append(record)
        invested = new_invested

    return pd.DataFrame(records, index=dates)


def first_signal_date(data: MarketData, window: int = MOVING_AVERAGE_WINDOW) -> pd.Timestamp:
    """First month-end at which the moving-average signal exists."""
    return data.prices[ASSETS].rolling(window).mean().dropna().index[0]


# --- Optimized weights (notebook section 7.1) --------------------------------
def optimal_weights(window_returns: pd.DataFrame, window_rf: pd.Series) -> tuple[float, float]:
    """Grid search over the VLUE weight: (maximum Sharpe weight, minimum variance weight).

    Vectorized version of the notebook loop; the first best weight wins ties, as in the loop.
    """
    w = WEIGHT_GRID[:, None]
    portfolio = w * window_returns[VALUE].to_numpy() + (1 - w) * window_returns[MOMENTUM].to_numpy()
    excess = portfolio - window_rf.to_numpy()
    sharpe = excess.mean(axis=1) / excess.std(axis=1, ddof=1)
    variance = portfolio.var(axis=1, ddof=1)
    return float(WEIGHT_GRID[np.argmax(sharpe)]), float(WEIGHT_GRID[np.argmin(variance)])


def optimized_vlue_weights(data: MarketData, dates, estimation_window: int = ESTIMATION_WINDOW) -> pd.DataFrame:
    """VLUE weight chosen at each date, using only the previous `estimation_window` monthly returns."""
    rows = []
    for date in dates:
        window = data.returns.loc[:date, ASSETS].iloc[-estimation_window:]
        if len(window) < estimation_window:
            continue
        max_sharpe, min_variance = optimal_weights(window, data.risk_free.loc[window.index])
        rows.append({"Date": date, MAX_SHARPE: max_sharpe, MIN_VARIANCE: min_variance})
    return pd.DataFrame(rows).set_index("Date")


def first_optimization_date(data: MarketData, rebalancing_months,
                            estimation_window: int = ESTIMATION_WINDOW) -> pd.Timestamp:
    """First month-end with a full estimation window (on a rebalancing date, if there are any)."""
    dates = data.returns.index[estimation_window - 1:]
    if rebalancing_months:
        dates = dates[dates.month.isin(rebalancing_months)]
    return dates[0]


# --- Putting it together -----------------------------------------------------
@dataclass(frozen=True)
class Settings:
    method: str = FIXED
    value_weight: float = 0.50
    rebalancing: str = "Quarterly"
    cost_bp: float = 10.0
    trend_filter: bool = False
    start: pd.Timestamp = EVALUATION_START
    end: pd.Timestamp = EVALUATION_END
    estimation_window: int = ESTIMATION_WINDOW      # months, optimized weights only
    moving_average_window: int = MOVING_AVERAGE_WINDOW  # months, trend filter only


@dataclass
class Result:
    settings: Settings
    formation: pd.Timestamp
    returns: pd.DataFrame          # net monthly log returns: Strategy, SPY, VLUE, MTUM
    backtest: pd.DataFrame         # month-by-month detail of the strategy
    risk_free: pd.Series
    statistics: pd.DataFrame       # one column per series, one row per measure
    weights: pd.DataFrame | None = None   # optimized VLUE weights, if any
    notes: list[str] = field(default_factory=list)


def buy_and_hold(returns: pd.DataFrame, ticker: str, transaction_cost: float) -> pd.Series:
    full_weight = pd.DataFrame({ticker: 1.0}, index=returns.index)
    return run_backtest(returns[[ticker]], full_weight, [], transaction_cost)["Net return"]


def run_strategy(data: MarketData, settings: Settings) -> Result:
    months = REBALANCING[settings.rebalancing]
    transaction_cost = settings.cost_bp / 10_000
    formation = pd.Timestamp(settings.start)
    notes: list[str] = []

    if settings.method != FIXED:
        first = first_optimization_date(data, months, settings.estimation_window)
        if formation < first:
            formation = first
            notes.append(
                f"Optimized weights need {settings.estimation_window} months of history, "
                f"so this portfolio starts at the end of {first:%B %Y}."
            )
    elif settings.trend_filter:
        first = first_signal_date(data, settings.moving_average_window)
        if formation < first:
            formation = first
            notes.append(
                f"A {settings.moving_average_window}-month average needs that many prices, "
                f"so this portfolio starts at the end of {first:%B %Y}."
            )

    index = data.returns.index
    sample = data.returns.loc[(index > formation) & (index <= settings.end)]
    rf = data.risk_free.loc[sample.index]

    weights = None
    if settings.method == FIXED:
        target_shares = pd.Series({VALUE: settings.value_weight, MOMENTUM: 1 - settings.value_weight})
        if settings.trend_filter:
            signal = trend_signal(data.prices, settings.moving_average_window)
            backtest = run_trend_backtest(sample[ASSETS], rf, signal, months, transaction_cost, target_shares)
        else:
            targets = pd.DataFrame({VALUE: target_shares[VALUE], MOMENTUM: target_shares[MOMENTUM]},
                                   index=sample.index)
            backtest = run_backtest(sample[ASSETS], targets, months, transaction_cost)
    else:
        estimation_dates = [formation] + [
            d for d in sample.index if d.month in months and d != sample.index[-1]
        ]
        weights = optimized_vlue_weights(data, estimation_dates, settings.estimation_window)
        chosen = weights[settings.method]
        monthly = chosen.reindex(sample.index.union([formation])).ffill().loc[sample.index]
        targets = pd.DataFrame({VALUE: monthly, MOMENTUM: 1 - monthly})
        initial = pd.Series({VALUE: chosen[formation], MOMENTUM: 1 - chosen[formation]})
        backtest = run_backtest(sample[ASSETS], targets, months, transaction_cost, initial_weights=initial)

    spy = buy_and_hold(sample, BENCHMARK, transaction_cost)
    returns = pd.DataFrame({
        STRATEGY: backtest["Net return"],
        BENCHMARK: spy,
        VALUE: buy_and_hold(sample, VALUE, transaction_cost),
        MOMENTUM: buy_and_hold(sample, MOMENTUM, transaction_cost),
    })
    statistics = pd.DataFrame({c: summary_statistics(returns[c], spy, rf) for c in returns.columns})

    return Result(settings=settings, formation=formation, returns=returns, backtest=backtest,
                  risk_free=rf, statistics=statistics, weights=weights, notes=notes)


def calendar_year_returns(returns: pd.DataFrame) -> pd.DataFrame:
    """Compounded simple return per calendar year."""
    return np.exp(returns.groupby(returns.index.year).sum()) - 1


def rolling_sharpe(returns: pd.Series, rf: pd.Series, window: int = 36) -> pd.Series:
    excess = returns - rf
    return (excess.rolling(window).mean() * PERIODS_PER_YEAR) / (
        excess.rolling(window).std() * np.sqrt(PERIODS_PER_YEAR)
    )


# --- Drawdown episodes (notebook section 6.3) --------------------------------
def worst_drawdown(returns: pd.Series, start: pd.Timestamp) -> dict:
    """Depth, peak, trough and recovery of the deepest drawdown."""
    wealth = wealth_index(returns, start)
    drawdown = drawdown_series(returns, start)
    trough = drawdown.idxmax()
    peak = wealth[:trough].idxmax()
    recovered = wealth[trough:][wealth[trough:] >= wealth[peak]]
    recovery = recovered.index[0] if len(recovered) > 0 else None
    return {
        "Maximum drawdown": drawdown.max(),
        "Peak": peak,
        "Trough": trough,
        "Recovered": recovery,
        "Months underwater": (len(wealth[peak:recovery]) - 1) if recovery is not None else None,
    }


# --- Diversification (notebook section 4.4) ----------------------------------
def factor_correlations(data: MarketData, index: pd.Index) -> tuple[float, float]:
    """Raw and market-adjusted (residual) correlation of VLUE and MTUM monthly returns."""
    returns = data.returns.loc[index]
    rf = data.risk_free.loc[index]
    raw = returns[VALUE].corr(returns[MOMENTUM])
    *_, value_residuals = alpha_beta(returns[VALUE], returns[BENCHMARK], rf)
    *_, momentum_residuals = alpha_beta(returns[MOMENTUM], returns[BENCHMARK], rf)
    return raw, value_residuals.corr(momentum_residuals)


# --- How certain are the estimates? (notebook section 10.5) ---------------------
def difference_interval(differences: pd.Series) -> dict:
    """Annualized average of paired monthly differences with its standard error, 95% interval and t-stat."""
    n = len(differences)
    annual_mean = differences.mean() * PERIODS_PER_YEAR
    standard_error = differences.std() / np.sqrt(n) * PERIODS_PER_YEAR
    t_critical = stats.t.ppf(0.975, n - 1)
    return {"Estimate": annual_mean, "Standard error": standard_error,
            "Lower": annual_mean - t_critical * standard_error,
            "Upper": annual_mean + t_critical * standard_error,
            "t-statistic": annual_mean / standard_error}


def alpha_interval(returns: pd.Series, benchmark_returns: pd.Series, rf: pd.Series) -> dict:
    """Annualized alpha against the benchmark with its standard error and 95% interval (OLS)."""
    regression = sm.OLS(returns - rf, sm.add_constant(benchmark_returns - rf)).fit()
    lower, upper = regression.conf_int().iloc[0] * PERIODS_PER_YEAR
    return {"Estimate": regression.params.iloc[0] * PERIODS_PER_YEAR,
            "Standard error": regression.bse.iloc[0] * PERIODS_PER_YEAR,
            "Lower": lower, "Upper": upper, "t-statistic": regression.tvalues.iloc[0]}


def correlation_interval(correlation: float, n: int) -> tuple[float, float]:
    """95% interval for a correlation from the Fisher transformation."""
    z, standard_error = np.arctanh(correlation), 1 / np.sqrt(n - 3)
    return float(np.tanh(z - 1.96 * standard_error)), float(np.tanh(z + 1.96 * standard_error))


# --- Monte Carlo (notebook section 9) -----------------------------------------
MONTE_CARLO_PATHS = 10_000
RANDOM_SEED = 2270


def simulate_wealth(mean_vector, covariance_matrix, years: int, initial: float,
                    paths: int = MONTE_CARLO_PATHS, seed: int = RANDOM_SEED) -> np.ndarray:
    """Wealth paths (paths x months x 2) from a bivariate normal of monthly log returns."""
    np.random.seed(seed)                       # same generator and seed as the notebook
    simulated = np.random.multivariate_normal(mean_vector, covariance_matrix,
                                              size=(paths, years * PERIODS_PER_YEAR))
    return initial * np.exp(simulated.cumsum(axis=1))


def monte_carlo(result: Result, years: int = 10, initial: float = 100_000, cautious: bool = False):
    """Simulate the strategy and SPY; return (summary table, wealth paths).

    `cautious` halves the historical excess return over T-bills, as in notebook section 9.3.
    """
    inputs = result.returns[[STRATEGY, BENCHMARK]]
    mean_vector = inputs.mean().values
    covariance_matrix = inputs.cov().values
    if cautious:
        average_rf = result.risk_free.mean()
        mean_vector = average_rf + 0.5 * (mean_vector - average_rf)
    paths = simulate_wealth(mean_vector, covariance_matrix, years, initial)
    final = paths[:, -1, :]

    summary = {}
    for i, column in enumerate(inputs.columns):
        peaks = np.maximum.accumulate(np.maximum(paths[:, :, i], initial), axis=1)
        max_drawdowns = ((peaks - paths[:, :, i]) / peaks).max(axis=1)
        median = np.percentile(final[:, i], 50)
        summary[column] = {
            "Worst 5% (5th percentile)": np.percentile(final[:, i], 5),
            "Median": median,
            "Best 5% (95th percentile)": np.percentile(final[:, i], 95),
            "Median annual return": (median / initial) ** (1 / years) - 1,
            "Probability of losing money": np.mean(final[:, i] < initial),
            "Probability of a drawdown > 25%": np.mean(max_drawdowns > 0.25),
        }
    summary = pd.DataFrame(summary)
    summary.loc["Probability strategy ends above SPY", STRATEGY] = np.mean(final[:, 0] > final[:, 1])
    return summary, paths
