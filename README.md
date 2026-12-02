# Value & Momentum

Interactive backtest of a 50/50 portfolio of two US factor ETFs, **VLUE** (iShares MSCI USA Value Factor) and
**MTUM** (iShares MSCI USA Momentum Factor), rebalanced quarterly and compared with the S&P 500 (**SPY**).

Built for the 2270 Financial Modeling group assignment at Nova School of Business and Economics. The app lets you change the main
assumptions and see the resulting performance against the benchmark:

- allocation rule: fixed weights (any VLUE/MTUM split), maximum Sharpe or minimum variance (36-month window)
- rebalancing frequency: monthly, quarterly, semi-annual, annual or never
- transaction costs, in basis points per unit of turnover
- a 10-month moving-average trend filter (Faber, 2007)
- the sample period, within February 2014 – December 2025
- the investment amount, horizon and return scenario of a 10-year Monte Carlo outlook
- the estimation window for optimized weights (24–60 months) and the trend filter's moving average (6–12 months)

**Live app:** https://value-momentum-app.streamlit.app

**Group D:** João Gomes (56544), Derek Lesbats (72502), Alexander Elgazar (79070), Duarte Rito (79894),
Albert Andersen (80755), Alexander Brodbeck (82472)

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `strategy.py` | Data download, backtest and performance measures, taken from the notebook |
| `charts.py` | Plotly figures |
| `value_momentum_backtest.ipynb` | The group notebook behind the prospectus |
| `tests/test_notebook_consistency.py` | Checks that `strategy.py` reproduces the notebook's tables |
| `tests/test_assumptions.py` | Checks that every control changes the backtest exactly as labelled |
| `.streamlit/config.toml` | Theme |
| `assets/` | Nova SBE logo and team photos |

## Data

Adjusted daily prices from Yahoo Finance (`yfinance`), converted to month-end, and the 3-month Treasury bill
rate (TB3MS) from FRED. Both are downloaded when the app starts; no data files are stored in the repository.

## Run locally

Requires Python 3.11 or newer.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Check consistency with the notebook

```bash
pip install pytest
python -m pytest -q
```

The tests download the data and compare the app's results with the values printed in the notebook
(base case, optimized portfolios, trend filter, cost and rebalancing sensitivity).
