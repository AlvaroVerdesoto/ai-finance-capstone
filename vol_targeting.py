# %% [markdown]
# # Machine Learning Volatility Forecasts for Volatility-Managed Equity Allocation
#
# **AI for Finance, Capstone (Type A).** Reproducible notebook: every table and figure in the manuscript is produced by this file, top to bottom.
#
# **Question.** Does a better forecast of next-month S&P 500 volatility translate into a better volatility-targeted equity portfolio, after transaction costs and leverage costs, than (i) buy and hold and (ii) the industry-standard rule that scales exposure by trailing realized volatility?
#
# **Pipeline.**
# 1. Data: SPY (total return, OHLC) from Yahoo Finance, VIX from CBOE, and the 3-month T-bill rate; frozen CSV copies are stored in `data/` so results do not drift when sources revise history.
# 2. Target: annualized realized volatility over the next 21 trading days, modelled in logs.
# 3. Forecasters: trailing RV (naive), EWMA (RiskMetrics), GJR-GARCH(1,1)-t, HAR-RV (Corsi 2009), HAR-X (linear, full feature set), XGBoost (same features, tuned with purged and embargoed walk-forward CV).
# 4. All models are re-estimated on expanding windows and forecast strictly out of sample from 2005 onward.
# 5. Strategy: weight on SPY = min(target vol / forecast vol, leverage cap), rest in T-bills; costs on turnover and a spread on borrowing.
# 6. Evaluation: statistical loss (QLIKE, MSE, Diebold Mariano), financial metrics (Sharpe, Sortino, max drawdown, Calmar, turnover, alpha), block bootstrap on Sharpe differences, robustness across subperiods, costs, leverage caps, target vol and rebalancing frequency, and SHAP interpretation.

# %%
# Colab ships without arch; install anything missing (no-op locally if requirements.txt is installed)
import importlib, subprocess, sys
for pkg in ["arch", "xgboost", "statsmodels"]:
    if importlib.util.find_spec(pkg) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

# %%
import os, warnings, time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import xgboost as xgb
from arch import arch_model

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
SEED = 42
np.random.seed(SEED)

# ---------------- configuration ----------------
DATA_DIR   = os.environ.get("CAP_DATA_DIR", "data")
FIG_DIR    = "figures"; TAB_DIR = "tables"
os.makedirs(FIG_DIR, exist_ok=True); os.makedirs(TAB_DIR, exist_ok=True)
START      = os.environ.get("CAP_START", "1993-01-29")   # SPY inception
END        = os.environ.get("CAP_END",   "2025-12-31")   # frozen sample end
TEST_START = os.environ.get("CAP_TEST_START", "2005-01-01")
H          = 21          # forecast horizon (trading days, about one month)
ANN        = 252
TARGET_VOL = 0.15        # annual volatility target of the strategy
LEV_CAP    = 1.5         # maximum exposure to equities (Reg T style limit)
COST_BPS   = 5           # one-way cost per unit of turnover, in bps of NAV
BORROW_SPREAD = 0.005    # annual spread over the T-bill rate paid on leverage
REBAL      = 5           # main specification: rebalance weekly (every 5 trading days)
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})
print("Config:", dict(START=START, END=END, TEST_START=TEST_START, H=H, TARGET_VOL=TARGET_VOL,
                      LEV_CAP=LEV_CAP, COST_BPS=COST_BPS, REBAL=REBAL))

# %% [markdown]
# ## 1. Data
# Frozen CSVs in `data/` are used. If they are not next to the notebook (for example in Colab), they are fetched from the project repository on GitHub, and only as a last resort from the original sources. SPY adjusted close gives total returns (dividends reinvested); unadjusted high and low feed the Parkinson range estimator (the ratio high/low is unaffected by adjustment). The risk-free rate is the 3-month T-bill rate in percent, forward filled over the last days of December 2025.

# %%
SOURCES = {
    # SPY daily OHLC and dividend-adjusted close, Yahoo Finance (frozen copy in data/spy.csv)
    "spy.csv": "yfinance:SPY",
    # CBOE VIX daily close, mirror of CBOE's official history
    "vix.csv": "https://raw.githubusercontent.com/datasets/finance-vix/main/data/vix-daily.csv",
    # 3-month T-bill rate in % (FRED DTB3 based), from the us-market-data project
    "rf.csv": "https://raw.githubusercontent.com/SteelCerberus/us-market-data/main/data/us_market_data.csv",
}

# Frozen copies used in the manuscript, served from the project repository (used when data/ is not
# next to the notebook, e.g. when it is opened directly in Google Colab)
REPO_DATA = "https://raw.githubusercontent.com/AlvaroVerdesoto/ai-finance-capstone/main/data/"

def download_if_missing():
    """Fills data/ if a file is missing: first from the repository's frozen copies (identical results),
    then, only if that fails, from the original sources (results may differ slightly)."""
    os.makedirs(DATA_DIR, exist_ok=True)
    for f, src in SOURCES.items():
        path = os.path.join(DATA_DIR, f)
        if os.path.exists(path):
            continue
        try:
            pd.read_csv(REPO_DATA + f).to_csv(path, index=False)
            print(f"loaded frozen {f} from the project repository")
            continue
        except Exception as e:
            print(f"repository copy of {f} unavailable ({e}); downloading from the original source")
        if src.startswith("yfinance:"):
            import yfinance as yf
            d = yf.download(src.split(":")[1], start="1993-01-01", end="2026-01-01", auto_adjust=False, progress=False)
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            d.index.name = "Date"; d[["Open", "High", "Low", "Close", "Adj Close"]].to_csv(path)
        elif f == "vix.csv":
            d = pd.read_csv(src).rename(columns={"DATE": "Date", "CLOSE": "Close"})[["Date", "Close"]]
            d.to_csv(path, index=False)
        else:
            d = pd.read_csv(src)[["Date", "Risk Free Rate"]].rename(columns={"Risk Free Rate": "Close"})
            d[d["Date"] >= "1990-01-01"].to_csv(path, index=False)
        print(f"downloaded {f}")

download_if_missing()

def load(name):
    df = pd.read_csv(os.path.join(DATA_DIR, name), parse_dates=["Date"], index_col="Date")
    return df.sort_index()

spy = load("spy.csv"); vix = load("vix.csv")["Close"].rename("vix"); rf = load("rf.csv")["Close"].rename("rf_pct")
spy = spy.loc[START:END]
df = spy[["Open", "High", "Low", "Close", "Adj Close"]].copy()
# align on SPY trading days; VIX and T-bill gaps (holidays) are forward filled, never back filled
df = df.join(vix, how="left").join(rf, how="left")
n_missing = df[["vix", "rf_pct"]].isna().sum()
df[["vix", "rf_pct"]] = df[["vix", "rf_pct"]].ffill()
df = df.dropna()
print("Missing values before forward fill:", n_missing.to_dict())
print(f"Sample: {df.index[0].date()} to {df.index[-1].date()}, {len(df):,} trading days")

# %% [markdown]
# ## 2. Returns, target and features
# All features are known at the close of day *t*. The target is realized volatility over days *t+1 ... t+21*. The weight chosen at *t* earns the return of *t+1*, so no information from the holding period enters the decision.

# %%
df["ret"] = np.log(df["Adj Close"]).diff()                       # total return, log
df["rf"]  = df["rf_pct"] / 100 / ANN                                 # daily risk-free (approximation)
df["sret"] = np.exp(df["ret"]) - 1                                # simple return for the portfolio
r2 = df["ret"] ** 2
pk = (np.log(df["High"] / df["Low"]) ** 2) / (4 * np.log(2))      # Parkinson daily variance
floor = 1e-8

# target: forward realized vol (annualized), in logs
fwd_var = r2[::-1].rolling(H).sum()[::-1].shift(-1)               # sum r^2 over t+1..t+H
df["rv_fwd"] = np.sqrt(fwd_var * ANN / H)
df["y"] = np.log(df["rv_fwd"])

def ann_logvol(var_daily):
    return 0.5 * np.log(np.maximum(var_daily, floor) * ANN)

F = pd.DataFrame(index=df.index)
F["har_d"] = ann_logvol(r2)                                       # HAR daily component
F["har_w"] = ann_logvol(r2.rolling(5).mean())                     # weekly
F["har_m"] = ann_logvol(r2.rolling(22).mean())                    # monthly
F["har_q"] = ann_logvol(r2.rolling(63).mean())                    # quarterly
F["pk_d"]  = ann_logvol(pk)
F["pk_w"]  = ann_logvol(pk.rolling(5).mean())
F["pk_m"]  = ann_logvol(pk.rolling(22).mean())
F["log_vix"] = np.log(df["vix"] / 100)
F["vrp"]   = F["log_vix"] - F["har_m"]                            # implied minus realized (log)
F["ret_1"] = df["ret"]
F["ret_5"] = df["ret"].rolling(5).sum()
F["ret_22"] = df["ret"].rolling(22).sum()
F["dd_63"] = np.log(df["Adj Close"] / df["Adj Close"].rolling(63).max())   # drawdown from 3m high
HAR_COLS = ["har_d", "har_w", "har_m"]
X_COLS = list(F.columns)
df = df.join(F)
df["rv_trail"] = np.sqrt(r2.rolling(H).mean() * ANN)              # naive forecaster input
data = df.dropna(subset=X_COLS + ["ret"]).copy()
print(f"Usable rows after warm-up: {len(data):,}; features: {X_COLS}")

# %% [markdown]
# ### Stationarity check
# Prices are non-stationary; the model never sees price levels. Log volatility and returns are tested with ADF.

# %%
from statsmodels.tsa.stattools import adfuller
adf = {c: adfuller(data[c].dropna(), maxlag=22, autolag=None)[1] for c in ["y", "har_m", "log_vix", "ret_22"]}
adf["log price (for contrast)"] = adfuller(np.log(data["Adj Close"]), maxlag=22, autolag=None)[1]
adf = pd.Series(adf, name="ADF p-value"); print(adf.round(4))

# %% [markdown]
# ## 3. Forecasting models
# Each model produces, for every day *t* in the test period, a forecast of log annualized volatility over *t+1 ... t+21* using only data up to *t*.
# * **Naive**: trailing 21-day realized vol (what most vol-targeting products use).
# * **EWMA**: RiskMetrics, lambda = 0.94.
# * **GJR-GARCH(1,1)-t**: re-estimated every 21 days on an expanding window; parameters frozen between re-estimations, filtering uses data to *t* only.
# * **HAR-RV**: OLS of log forward vol on daily, weekly, monthly log RV.
# * **HAR-X**: OLS on the full feature set (same information as XGBoost; isolates the value of non-linearity).
# * **XGBoost**: same features; hyperparameters chosen by purged and embargoed walk-forward CV on the initial training window only; re-fitted every year on an expanding window.
#
# **Leakage control.** The target at *t* overlaps the next 20 targets. Any training observation whose 21-day target window reaches into the validation or test block is purged, and a 21-day embargo follows each validation block (Lopez de Prado, 2018).

# %%
test_idx = data.index[data.index >= TEST_START]
y_all = data["y"]
preds = pd.DataFrame(index=test_idx)

# Naive and EWMA
preds["Naive"] = np.log(data.loc[test_idx, "rv_trail"])
ewma = r2.loc[data.index[0]:].ewm(alpha=1 - 0.94, adjust=False).mean()
preds["EWMA"] = 0.5 * np.log(ewma.loc[test_idx] * ANN)

# GJR-GARCH(1,1) with Student t, expanding window, refit every H days
t0 = time.time()
ret_pct = data["ret"] * 100
am = arch_model(ret_pct, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t", rescale=False)
garch = pd.Series(index=test_idx, dtype=float)
refit_dates = test_idx[::H]
for i, d in enumerate(refit_dates):
    last = data.index.get_loc(d)          # estimation sample ends at d (inclusive)
    res = am.fit(last_obs=last + 1, disp="off", show_warning=False)
    end = refit_dates[i + 1] if i + 1 < len(refit_dates) else test_idx[-1] + pd.Timedelta(days=1)
    block = test_idx[(test_idx >= d) & (test_idx < end)]
    # forecasts made at each date in block with frozen parameters
    fc = am.fix(res.params).forecast(horizon=H, start=block[0], reindex=True).variance
    v = fc.loc[block].sum(axis=1) / 1e4                      # sum of daily variances, in decimals
    garch.loc[block] = 0.5 * np.log(v * ANN / H)
preds["GARCH"] = garch
print(f"GARCH done in {time.time()-t0:.0f}s ({len(refit_dates)} re-estimations)")

# %% [markdown]
# `am.fix(params).forecast(start=...)` filters the conditional variance with the frozen parameters through each date and forecasts from it, so the forecast at *t* uses returns up to *t* only. Parameter estimates use data to the re-estimation date only.

# %%
def lognormal_adj(resid):
    """E[vol] = exp(mu + s^2/2) when log vol is normal; keeps forecasts unbiased in levels."""
    return 0.5 * np.var(resid)

def purged_train_mask(train_index, cutoff):
    """Training rows whose 21-day target window ends strictly before cutoff."""
    pos_cut = data.index.get_loc(cutoff)
    pos = np.array([data.index.get_loc(d) for d in train_index])
    return pos + H < pos_cut

def expanding_linear(cols, name, refit_every="YE"):
    out = pd.Series(index=test_idx, dtype=float)
    years = sorted(set(test_idx.year))
    for yr in years:
        block = test_idx[test_idx.year == yr]
        cutoff = block[0]
        tr = data.index[data.index < cutoff]
        tr = tr[purged_train_mask(tr, cutoff)]
        Xtr = sm.add_constant(data.loc[tr, cols]); ytr = y_all.loc[tr]
        m = sm.OLS(ytr, Xtr).fit()
        out.loc[block] = m.predict(sm.add_constant(data.loc[block, cols], has_constant="add")) + lognormal_adj(m.resid)
    preds[name] = out
    return m

har_last = expanding_linear(HAR_COLS, "HAR")
harx_last = expanding_linear(X_COLS, "HAR-X")
print(har_last.params.round(3))

# %% [markdown]
# ### XGBoost: design choices
# Two problems with a plain tree model on volatility, and the fix for each:
# 1. **Trees cannot extrapolate.** A tree predicts averages of training targets, so in a crisis more extreme than anything in the training window (2008, March 2020) it caps the forecast exactly when it matters. Fix: XGBoost models the *residual* of the HAR forecast (fitted on the same training window). The linear part carries persistence and extrapolates; the trees learn non-linear corrections (VIX regimes, leverage effect, interactions).
# 2. **Loss alignment.** Training on squared error treats over- and under-prediction alike, but a risk-targeting investor is hurt more by under-predicting volatility. Fix: a custom QLIKE objective, the same loss used to evaluate forecasts. With prediction *f* (log vol) and realized log vol *y*: loss = e^{2(y-f)} - 2(y-f) - 1, gradient = 2 - 2e^{2(y-f)}, Hessian = 4e^{2(y-f)}.
#
# Hyperparameters are chosen by purged walk-forward CV on the initial training window only (pre-2005), then frozen. The model is re-fitted every January on an expanding window.

# %%
init_train = data.index[data.index < TEST_START]
init_train = init_train[purged_train_mask(init_train, test_idx[0])]

def purged_walk_forward_splits(idx, n_splits=5, min_train_frac=0.4):
    """Expanding-window folds. The last H training rows before each validation block are purged
    because their 21-day targets overlap the validation period."""
    n = len(idx); start = int(n * min_train_frac); fold = (n - start) // n_splits
    for k in range(n_splits):
        v0, v1 = start + k * fold, (start + (k + 1) * fold if k < n_splits - 1 else n)
        yield np.arange(0, max(0, v0 - H)), np.arange(v0, v1)

def qlike_logvol(y_true_log, y_pred_log):
    """QLIKE on variances: s2/h - log(s2/h) - 1 (Patton 2011)."""
    s2 = np.exp(2 * np.asarray(y_true_log)); h = np.exp(2 * np.asarray(y_pred_log))
    return np.mean(s2 / h - np.log(s2 / h) - 1)

def qlike_obj(pred, dtrain):
    e = np.exp(2 * (dtrain.get_label() - pred))
    return 2 - 2 * e, 4 * e

def fit_hybrid(tr_index, params):
    """HAR on tr_index, then XGBoost (QLIKE objective) on the HAR residual."""
    har = sm.OLS(y_all.loc[tr_index], sm.add_constant(data.loc[tr_index, HAR_COLS])).fit()
    resid = y_all.loc[tr_index] - har.fittedvalues
    p = dict(max_depth=params["max_depth"], eta=params["eta"], min_child_weight=params["min_child_weight"],
             subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, base_score=float(resid.mean()),
             seed=SEED, nthread=4, tree_method="hist")
    bst = xgb.train(p, xgb.DMatrix(data.loc[tr_index, X_COLS].values, label=resid.values),
                    num_boost_round=params["n_estimators"], obj=qlike_obj)
    return har, bst

def predict_hybrid(har, bst, idx):
    base = har.predict(sm.add_constant(data.loc[idx, HAR_COLS], has_constant="add")).values
    return base + bst.predict(xgb.DMatrix(data.loc[idx, X_COLS].values))

grid = [dict(max_depth=d, eta=0.03, n_estimators=n, min_child_weight=m)
        for d in [2, 3] for n in [100, 200, 400] for m in [20, 50]]
cv_rows = []; t0 = time.time()
for g in grid:
    scores = []
    for tr, va in purged_walk_forward_splits(init_train):
        har, bst = fit_hybrid(init_train[tr], g)
        scores.append(qlike_logvol(y_all.loc[init_train[va]], predict_hybrid(har, bst, init_train[va])))
    # HAR-only score on the same folds, for reference
    cv_rows.append({**{k: g[k] for k in ["max_depth", "n_estimators", "min_child_weight"]},
                    "cv_qlike": np.mean(scores), "cv_qlike_sd": np.std(scores)})
har_cv = []
for tr, va in purged_walk_forward_splits(init_train):
    h = sm.OLS(y_all.loc[init_train[tr]], sm.add_constant(data.loc[init_train[tr], HAR_COLS])).fit()
    har_cv.append(qlike_logvol(y_all.loc[init_train[va]], h.predict(sm.add_constant(data.loc[init_train[va], HAR_COLS], has_constant="add")) + lognormal_adj(h.resid)))
cv = pd.DataFrame(cv_rows).sort_values("cv_qlike")
best = grid[cv.index[0]]
print(f"CV done in {time.time()-t0:.0f}s. HAR CV QLIKE = {np.mean(har_cv):.4f}. Best hybrid: "
      f"{ {k: best[k] for k in ['max_depth','n_estimators','min_child_weight']} } with CV QLIKE {cv.iloc[0]['cv_qlike']:.4f}")
cv.to_csv(f"{TAB_DIR}/tableA1_cv_grid.csv", index=False)
cv.head(6)

# %%
xgb_pred = pd.Series(index=test_idx, dtype=float)
xgb_models = {}
for yr in sorted(set(test_idx.year)):
    block = test_idx[test_idx.year == yr]
    tr = data.index[data.index < block[0]]
    tr = tr[purged_train_mask(tr, block[0])]
    har, bst = fit_hybrid(tr, best)
    xgb_pred.loc[block] = predict_hybrid(har, bst, block)
    xgb_models[yr] = bst
preds["XGBoost"] = xgb_pred
# Forecast combination: equal-weight average of the three model families (econometric, linear ML-style, tree ML)
preds["Ensemble"] = preds[["GARCH", "HAR-X", "XGBoost"]].mean(axis=1)
MODELS = ["Naive", "EWMA", "GARCH", "HAR", "HAR-X", "XGBoost", "Ensemble"]
preds = preds[MODELS]
print(preds.describe().T[["mean", "std", "min", "max"]])

# %% [markdown]
# ## 4. Statistical forecast evaluation
# Evaluated where the 21-day target is observable. QLIKE is the preferred loss for volatility forecasts because it is robust to noise in the realized-variance proxy and penalizes under-prediction more, which is the costly error for a risk-targeting investor. Diebold Mariano tests use Newey West standard errors with 21 lags (overlapping targets).

# %%
ev = preds.join(data["y"]).dropna()
def mz_r2(y, f):
    return sm.OLS(y, sm.add_constant(f)).fit().rsquared
def dm_test(l1, l2, lags=H):
    d = l1 - l2
    m = sm.OLS(d, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return m.tvalues.iloc[0], m.pvalues.iloc[0]
def qlike_vec(y, f):
    s2, h = np.exp(2 * y), np.exp(2 * f); return s2 / h - np.log(s2 / h) - 1

rows = []
for mname in MODELS:
    ql = qlike_vec(ev["y"], ev[mname]); se = (np.exp(ev["y"]) - np.exp(ev[mname])) ** 2
    t, p = dm_test(ql, qlike_vec(ev["y"], ev["Naive"]))
    rows.append({"Model": mname, "QLIKE": ql.mean(), "MSE (vol, x100)": se.mean() * 100,
                 "MZ R2 (log vol)": mz_r2(ev["y"], ev[mname]),
                 "Bias (log vol)": (ev[mname] - ev["y"]).mean(),
                 "DM t vs Naive": t if mname != "Naive" else np.nan, "DM p": p if mname != "Naive" else np.nan})
stat_tab = pd.DataFrame(rows).set_index("Model")
stat_tab["QLIKE vs Naive"] = stat_tab["QLIKE"] / stat_tab.loc["Naive", "QLIKE"] - 1
stat_tab.to_csv(f"{TAB_DIR}/table1_forecast_accuracy.csv")
stat_tab

# %%
# XGBoost vs HAR-X: does non-linearity add anything over the same information set?
t_x, p_x = dm_test(qlike_vec(ev["y"], ev["XGBoost"]), qlike_vec(ev["y"], ev["HAR-X"]))
t_h, p_h = dm_test(qlike_vec(ev["y"], ev["XGBoost"]), qlike_vec(ev["y"], ev["HAR"]))
print(f"DM XGBoost vs HAR-X: t={t_x:.2f}, p={p_x:.3f} | XGBoost vs HAR: t={t_h:.2f}, p={p_h:.3f}")

# %%
fig, ax = plt.subplots(figsize=(9, 3.2))
ax.plot(np.exp(ev["y"]), color="0.75", lw=0.8, label="Realized (next 21d)")
ax.plot(np.exp(ev["Naive"]), lw=0.8, label="Naive (trailing 21d)")
ax.plot(np.exp(ev["XGBoost"]), lw=0.8, label="XGBoost")
ax.set_ylabel("Annualized volatility"); ax.set_title("Out-of-sample volatility forecasts vs realized")
ax.legend(loc="upper right", frameon=False); fig.tight_layout(); fig.savefig(f"{FIG_DIR}/fig1_forecasts.png", dpi=200)
plt.show()

# %% [markdown]
# ## 5. Volatility-managed portfolio
# At each rebalance date *t*: weight in SPY *w = min(target vol / forecast vol, cap)*, remainder in T-bills. The weight earns the return from *t* to *t+1* onward until the next rebalance (it drifts with prices in between). Costs: `COST_BPS` per unit of turnover; leverage above 1 is financed at T-bill plus `BORROW_SPREAD`.

# %%
def run_strategy(vol_fc_log, rebal=REBAL, target=TARGET_VOL, cap=LEV_CAP, cost_bps=COST_BPS,
                 spread=BORROW_SPREAD, idx=None):
    idx = test_idx if idx is None else idx
    r = data.loc[idx, "sret"].values; rf = data.loc[idx, "rf"].values
    sig = np.exp(vol_fc_log.loc[idx].values)
    w_target = np.minimum(target / sig, cap)
    n = len(idx); w = np.zeros(n); pr = np.zeros(n); turn = np.zeros(n)
    cur = 0.0
    for t in range(n):
        # decide at close t-1 (the forecast is dated t-1), earn return of day t
        if t == 0 or (t - 1) % rebal == 0:
            new = w_target[t - 1] if t > 0 else w_target[0]
            turn[t] = abs(new - cur); cur = new
        w[t] = cur
        borrow = max(cur - 1, 0) * spread / ANN
        pr[t] = cur * r[t] + (1 - cur) * rf[t] - borrow - turn[t] * cost_bps / 1e4
        # drift the weight with relative performance
        cur = cur * (1 + r[t]) / (1 + pr[t]) if (1 + pr[t]) != 0 else cur
    return pd.DataFrame({"ret": pr, "w": w, "turnover": turn}, index=idx)

def perf(pr, rf, turnover=None):
    ex = pr - rf
    ann_ret = (1 + pr).prod() ** (ANN / len(pr)) - 1
    vol = pr.std() * np.sqrt(ANN)
    sharpe = ex.mean() / ex.std() * np.sqrt(ANN)
    down = ex[ex < 0].std() * np.sqrt(ANN)
    nav = (1 + pr).cumprod(); mdd = (nav / nav.cummax() - 1).min()
    out = {"Ann. return": ann_ret, "Ann. vol": vol, "Sharpe": sharpe, "Sortino": ex.mean() * ANN / down,
           "Max DD": mdd, "Calmar": ann_ret / abs(mdd), "Worst month": pr.rolling(21).apply(lambda x: (1 + x).prod() - 1).min()}
    # risk-target accuracy: realized vol in non-overlapping 21-day blocks vs the target
    blocks = pr.groupby(np.arange(len(pr)) // H).std() * np.sqrt(ANN)
    out["Vol-target RMSE"] = np.sqrt(np.mean((blocks - TARGET_VOL) ** 2))
    out["Months >20% vol"] = (blocks > 0.20).mean()
    if turnover is not None:
        out["Turnover (x/yr)"] = turnover.sum() / (len(pr) / ANN)
    return out

rf_t = data.loc[test_idx, "rf"]
bh = data.loc[test_idx, "sret"]
strat = {m: run_strategy(preds[m]) for m in MODELS}
# Oracle: perfect foresight of next-month vol (upper bound on the value of forecasting, not investable)
strat["Oracle (perfect foresight)"] = run_strategy(data.loc[test_idx, "y"].fillna(preds["Naive"]))

rows = {"Buy & hold SPY": perf(bh, rf_t, pd.Series(0, index=test_idx))}
for k, v in strat.items():
    rows[f"VT: {k}"] = perf(v["ret"], rf_t, v["turnover"])
for k, v in strat.items():
    rows[f"VT: {k}"]["Avg. weight"] = v["w"].mean()
rows["Buy & hold SPY"]["Avg. weight"] = 1.0
fin_tab = pd.DataFrame(rows).T
fin_tab.to_csv(f"{TAB_DIR}/table2_portfolio_performance.csv")
fin_tab

# %% [markdown]
# ### Risk-adjusted alpha versus buy and hold
# Regression of each strategy's excess return on SPY's excess return (Moreira and Muir, 2017). Newey West standard errors, 21 lags.

# %%
alpha_rows = {}
for k, v in strat.items():
    yv = v["ret"] - rf_t; xv = sm.add_constant(bh - rf_t)
    m = sm.OLS(yv, xv).fit(cov_type="HAC", cov_kwds={"maxlags": H})
    alpha_rows[k] = {"Alpha (ann.)": m.params.iloc[0] * ANN, "t(alpha)": m.tvalues.iloc[0],
                     "Beta": m.params.iloc[1], "Appraisal ratio": m.params.iloc[0] / np.std(m.resid) * np.sqrt(ANN)}
alpha_tab = pd.DataFrame(alpha_rows).T
alpha_tab.to_csv(f"{TAB_DIR}/table3_alpha.csv")
alpha_tab

# %% [markdown]
# ### Is the Sharpe improvement statistically reliable? Circular block bootstrap
# 2,000 resamples of 63-day blocks preserve volatility clustering and autocorrelation.

# %%
def block_boot_sharpe_diff(a, b, rf, n_boot=2000, block=63, seed=SEED):
    rng = np.random.default_rng(seed)
    ea, eb = (a - rf).values, (b - rf).values; n = len(ea)
    sr = lambda e: e.mean() / e.std() * np.sqrt(ANN)
    obs = sr(ea) - sr(eb); diffs = np.empty(n_boot)
    nb = int(np.ceil(n / block))
    for i in range(n_boot):
        starts = rng.integers(0, n, nb)
        ix = ((starts[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]
        diffs[i] = sr(ea[ix]) - sr(eb[ix])
    return obs, np.percentile(diffs, [2.5, 97.5]), (diffs <= 0).mean()

boot_rows = {}
for k in ["XGBoost", "Ensemble", "HAR", "GARCH", "Naive"]:
    obs, ci, p = block_boot_sharpe_diff(strat[k]["ret"], bh, rf_t)
    boot_rows[f"VT {k} vs Buy & hold"] = {"Sharpe diff": obs, "CI 2.5%": ci[0], "CI 97.5%": ci[1], "P(diff<=0)": p}
for k in ["XGBoost", "Ensemble", "HAR", "GARCH"]:
    obs, ci, p = block_boot_sharpe_diff(strat[k]["ret"], strat["Naive"]["ret"], rf_t)
    boot_rows[f"VT {k} vs VT Naive"] = {"Sharpe diff": obs, "CI 2.5%": ci[0], "CI 97.5%": ci[1], "P(diff<=0)": p}
boot_tab = pd.DataFrame(boot_rows).T
boot_tab.to_csv(f"{TAB_DIR}/table4_bootstrap.csv")
boot_tab

# %%
fig, axes = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
nav_bh = (1 + bh).cumprod()
axes[0].plot(nav_bh, color="0.3", lw=1, label="Buy & hold SPY")
for k, c in [("Naive", "tab:orange"), ("XGBoost", "tab:blue")]:
    axes[0].plot((1 + strat[k]["ret"]).cumprod(), lw=1, color=c, label=f"Vol-targeted ({k})")
axes[0].set_yscale("log"); axes[0].set_ylabel("Growth of $1 (log)"); axes[0].legend(frameon=False)
axes[0].set_title("Cumulative performance, out of sample, net of costs")
for k, c in [("Buy & hold", "0.3"), ("XGBoost", "tab:blue")]:
    nav = nav_bh if k == "Buy & hold" else (1 + strat[k]["ret"]).cumprod()
    axes[1].plot(nav / nav.cummax() - 1, lw=0.8, color=c, label=k)
axes[1].set_ylabel("Drawdown"); axes[1].legend(frameon=False, loc="lower left")
fig.tight_layout(); fig.savefig(f"{FIG_DIR}/fig2_performance.png", dpi=200); plt.show()

# %% [markdown]
# ## 6. Robustness
# Subperiods and stress episodes, transaction costs, leverage cap, volatility target, and rebalancing frequency.

# %%
ROB = ["Naive", "GARCH", "HAR", "XGBoost", "Ensemble"]
periods = {"2005-2009 (incl. GFC)": ("2005", "2009"), "2010-2019": ("2010", "2019"),
           f"2020-{test_idx[-1].year}": ("2020", str(test_idx[-1].year))}
sub_rows = []
for pname, (a, b) in periods.items():
    ix = test_idx[(test_idx >= a) & (test_idx <= f"{b}-12-31")]
    if len(ix) < 60: continue
    row = {"Period": pname, "B&H Sharpe": perf(bh.loc[ix], rf_t.loc[ix])["Sharpe"],
           "B&H MaxDD": perf(bh.loc[ix], rf_t.loc[ix])["Max DD"]}
    for k in ROB:
        p = perf(strat[k]["ret"].loc[ix], rf_t.loc[ix])
        row[f"{k} Sharpe"] = p["Sharpe"]; row[f"{k} MaxDD"] = p["Max DD"]
    sub_rows.append(row)
sub_tab = pd.DataFrame(sub_rows).set_index("Period")
sub_tab.to_csv(f"{TAB_DIR}/table5_subperiods.csv")
sub_tab

# %%
# Risk-target accuracy by subperiod: share of non-overlapping 21-day blocks with realized vol above 20%,
# and RMSE of block vol against the 15% target. This is the product promise of a vol-target fund.
rc_rows = []
for pname, (a, b) in periods.items():
    ix = test_idx[(test_idx >= a) & (test_idx <= f"{b}-12-31")]
    if len(ix) < 60: continue
    row = {"Period": pname}
    for k in ["Naive", "GARCH", "HAR", "XGBoost", "Ensemble"]:
        p_ = perf(strat[k]["ret"].loc[ix], rf_t.loc[ix])
        row[f"{k} >20%"] = p_["Months >20% vol"]; row[f"{k} RMSE"] = p_["Vol-target RMSE"]
    rc_rows.append(row)
rc_tab = pd.DataFrame(rc_rows).set_index("Period")
rc_tab.to_csv(f"{TAB_DIR}/table5b_risk_control_subperiods.csv")
rc_tab

# %%
# Stress episodes: cumulative return over each window
episodes = {"GFC (Sep08-Mar09)": ("2008-09-01", "2009-03-09"), "Euro crisis (Jul-Oct 2011)": ("2011-07-01", "2011-10-03"),
            "Volmageddon (Feb 2018)": ("2018-01-26", "2018-02-08"), "Q4 2018": ("2018-10-01", "2018-12-24"),
            "Covid crash (Feb-Mar 2020)": ("2020-02-19", "2020-03-23"), "2022 bear market": ("2022-01-03", "2022-10-12"),
            "Tariff shock (Apr 2025)": ("2025-04-02", "2025-04-08")}
ep_rows = {}
for e, (a, b) in episodes.items():
    ix = test_idx[(test_idx >= a) & (test_idx <= b)]
    if len(ix) < 2: continue
    ep_rows[e] = {"Buy & hold": (1 + bh.loc[ix]).prod() - 1,
                  **{f"VT {k}": (1 + strat[k]["ret"].loc[ix]).prod() - 1 for k in ROB},
                  "XGB avg weight": strat["XGBoost"]["w"].loc[ix].mean(),
                  "Naive avg weight": strat["Naive"]["w"].loc[ix].mean()}
ep_tab = pd.DataFrame(ep_rows).T
ep_tab.to_csv(f"{TAB_DIR}/table6_stress_episodes.csv")
ep_tab

# %%
# Sensitivity: costs, leverage cap, target vol, rebalancing frequency (Sharpe, net)
sens = []
for cost in [0, 5, 10, 20]:
    sens.append({"Setting": f"Cost {cost} bps", **{k: perf(run_strategy(preds[k], cost_bps=cost)["ret"], rf_t)["Sharpe"] for k in ROB}})
for cap in [1.0, 1.5, 2.0]:
    sens.append({"Setting": f"Leverage cap {cap}", **{k: perf(run_strategy(preds[k], cap=cap)["ret"], rf_t)["Sharpe"] for k in ROB}})
for tv in [0.10, 0.15, 0.20]:
    sens.append({"Setting": f"Target vol {int(tv*100)}%", **{k: perf(run_strategy(preds[k], target=tv)["ret"], rf_t)["Sharpe"] for k in ROB}})
for rb, lab in [(1, "daily"), (5, "weekly"), (21, "monthly")]:
    res = {k: run_strategy(preds[k], rebal=rb) for k in ROB}
    sens.append({"Setting": f"Rebalance {lab}", **{k: perf(v["ret"], rf_t)["Sharpe"] for k, v in res.items()},
                 "XGB turnover (x/yr)": res["XGBoost"]["turnover"].sum() / (len(test_idx) / ANN)})
sens_tab = pd.DataFrame(sens).set_index("Setting")
sens_tab.insert(0, "Buy & hold", perf(bh, rf_t)["Sharpe"])
sens_tab.to_csv(f"{TAB_DIR}/table7_sensitivity.csv")
sens_tab

# %% [markdown]
# ## 7. Interpretability: SHAP values of the XGBoost forecaster
# TreeSHAP contributions (computed natively by XGBoost) of the tree component, i.e. how each feature moves the forecast *away from HAR*, out of sample, using each year's model.

# %%
shap_all = []
for yr, m in xgb_models.items():
    block = test_idx[test_idx.year == yr]
    contrib = m.predict(xgb.DMatrix(data.loc[block, X_COLS].values), pred_contribs=True)
    shap_all.append(pd.DataFrame(contrib[:, :-1], index=block, columns=X_COLS))
shap_df = pd.concat(shap_all)
imp = shap_df.abs().mean().sort_values()
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
imp.plot.barh(ax=axes[0], color="tab:blue"); axes[0].set_title("Mean |SHAP|: correction to HAR (log vol)")
axes[1].scatter(data.loc[test_idx, "log_vix"], shap_df["log_vix"], s=2, alpha=0.3)
axes[1].set_xlabel("log VIX (decimal)"); axes[1].set_ylabel("SHAP of log VIX"); axes[1].set_title("Non-linear effect of VIX")
fig.tight_layout(); fig.savefig(f"{FIG_DIR}/fig3_shap.png", dpi=200); plt.show()
imp.sort_values(ascending=False).to_csv(f"{TAB_DIR}/table8_shap_importance.csv")
imp.sort_values(ascending=False)

# %%
# Weight dynamics: how fast does each rule cut exposure into the Covid crash?
ix = test_idx[(test_idx >= "2020-01-15") & (test_idx <= "2020-06-30")]
if len(ix):
    fig, ax = plt.subplots(figsize=(9, 2.8))
    for k in ["Naive", "GARCH", "XGBoost"]:
        ax.plot(strat[k]["w"].loc[ix], lw=1, label=k)
    ax.set_ylabel("Equity weight"); ax.set_title("Equity exposure through the Covid crash"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{FIG_DIR}/fig4_covid_weights.png", dpi=200); plt.show()

# %% [markdown]
# ## 8. Summary numbers for the manuscript

# %%
summary = {
    "sample_start": str(data.index[0].date()), "sample_end": str(data.index[-1].date()),
    "test_start": str(test_idx[0].date()), "n_test_days": int(len(test_idx)),
    "xgb_best_params": {k: best[k] for k in ["max_depth", "n_estimators", "min_child_weight"]},
    "dm_xgb_vs_harx": [round(t_x, 2), round(p_x, 3)], "dm_xgb_vs_har": [round(t_h, 2), round(p_h, 3)],
}
with open(f"{TAB_DIR}/summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
for name, t in [("Forecast accuracy", stat_tab), ("Portfolio", fin_tab), ("Alpha", alpha_tab), ("Bootstrap", boot_tab)]:
    print(f"\n== {name}\n{t.round(3).to_string()}")
