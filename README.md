# Machine Learning Volatility Forecasts for Volatility-Managed Equity Allocation

AI for Finance capstone (Type A), IE Business School, MiF AG-1. Author: Álvaro Verdesoto Phothirath.

The notebook forecasts next-month S&P 500 (SPY) volatility with six models (trailing RV, EWMA, GJR-GARCH, HAR, HAR-X, and an XGBoost correction to HAR trained on a QLIKE objective) plus an equal-weight ensemble. It then uses each forecast to run a 15% volatility-target allocation between SPY and T-bills, out of sample from January 2005 to December 2025, net of costs.

## Run it

**Google Colab (one click):** [Open in Colab](https://colab.research.google.com/github/AlvaroVerdesoto/ai-finance-capstone/blob/main/AI_Finance_Capstone_Vol_Targeting.ipynb), then Runtime → Run all. The first cell installs `arch` and `xgboost` if missing, and the notebook loads the frozen data from this repository automatically.

**Locally:**

```
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute AI_Finance_Capstone_Vol_Targeting.ipynb
```

The full run takes about one minute on a laptop CPU. Seeds are fixed (`SEED = 42`), and every table and figure in the manuscript is written to `tables/` and `figures/`.

`vol_targeting.py` is the same code as the notebook in plain Python (jupytext percent format).

## Data (frozen copies in `data/`)

| File | Content | Source |
|---|---|---|
| `spy.csv` | SPY daily OHLC and dividend-adjusted close, 29 Jan 1993 to 31 Dec 2025 | Yahoo Finance (chart API), downloaded 8 Dec 2026 |
| `vix.csv` | CBOE VIX daily close | CBOE history, mirrored at github.com/datasets/finance-vix |
| `rf.csv` | 3-month T-bill rate, % p.a. (FRED DTB3 based) | github.com/SteelCerberus/us-market-data |

The notebook reads the frozen files. If data/ is missing (as when the notebook is opened directly in Colab), it loads the same frozen files from this repository. Only if that fails does it re-download from the sources above (SPY through yfinance), and results can then differ slightly because Yahoo revises adjusted prices.

## Structure of the notebook

1. Data loading and alignment (forward fill only; never back fill)
2. Target (log realized vol over t+1..t+21) and features known at t; ADF tests
3. Forecasters, with expanding-window re-estimation; purged walk-forward CV for XGBoost
4. Statistical evaluation: QLIKE, MSE, Mincer Zarnowitz R², Diebold Mariano tests
5. Volatility-target portfolio: Sharpe, Sortino, drawdown, turnover, risk-target accuracy, alpha, block bootstrap
6. Robustness: subperiods, stress episodes, costs, leverage cap, target vol, rebalancing frequency
7. SHAP interpretation of the XGBoost component

## Dependencies

See `requirements.txt` (Python 3.10+).
