# pip install pandas numpy matplotlib yfinance
# Save as portfolio_compare.py and run: python portfolio_compare.py

import datetime as dt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
np.random.seed(42)

START = dt.date(2006, 3, 4)
END = dt.date(2026, 3, 4)

equity_stocks = ["NVDA", "IBM", "MSFT", "AAPL", "TSLA"]
short_bond_ticker = "SHY"

opt1_weights = {
    "SPY": 0.90,
    "SHY": 0.10
}

opt2_weights = {
    "TLT": 0.40,
    "SPY": 0.30,
    "IEF": 0.15,
    "GLD": 0.075,
    "DBC": 0.075,
}

all_tickers = sorted(set(list(opt1_weights.keys()) + list(opt2_weights.keys())))
dates = pd.date_range(start=START, end=END, freq="ME")

def fetch_with_yfinance(tickers, start, end):
    import yfinance as yf
    df = yf.download(tickers, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"),
                     interval="1mo", auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        adj = df["Adj Close"].copy()
    else:
        if "Adj Close" in df.columns:
            adj = pd.DataFrame(df["Adj Close"]).rename(columns={"Adj Close": tickers if isinstance(tickers, str) else tickers[0]})
        else:
            adj = pd.DataFrame(df["Close"]).rename(columns={"Close": tickers if isinstance(tickers, str) else tickers[0]})
    adj.index = pd.to_datetime(adj.index)
    adj = adj.resample("ME").last().reindex(dates).ffill().bfill()
    return adj

def synthetic_series(tickers, dates):
    n = len(dates)
    result = pd.DataFrame(index=dates, columns=tickers, dtype=float)
    params = {
        "NVDA": (0.18, 0.60),
        "TSLA": (0.18, 0.70),
        "MSFT": (0.12, 0.30),
        "AAPL": (0.12, 0.30),
        "IBM": (0.06, 0.25),
        "SHY": (0.02, 0.03),
        "SPY": (0.08, 0.18),
        "TLT": (0.04, 0.15),
        "IEF": (0.03, 0.07),
        "GLD": (0.03, 0.18),
        "DBC": (0.03, 0.25),
    }
    for t in tickers:
        mu, vol = params.get(t, (0.05, 0.20))
        monthly_mu = mu / 12.0
        monthly_sigma = vol / (12.0 ** 0.5)
        logrets = np.random.normal(loc=monthly_mu, scale=monthly_sigma, size=n)
        prices = 100.0 * np.exp(np.cumsum(logrets))
        result[t] = prices
    return result

use_synthetic = False
prices = None
try:
    prices = fetch_with_yfinance(all_tickers, START, END)
    if prices.isna().all(axis=0).any():
        raise ValueError("yfinance fetch returned NaNs; falling back to synthetic data.")
    print("Fetched data with yfinance for tickers:", ", ".join(all_tickers))
except Exception as e:
    print("Could not fetch live data (reason: {}). Using synthetic data instead.".format(str(e)))
    use_synthetic = True
    prices = synthetic_series(all_tickers, dates)

returns = prices.pct_change().fillna(0.0)

def simulate_portfolio(weights, returns, rebalance_months=6, start_value=10000.0):
    tickers = sorted(weights.keys())
    initial_prices = prices.loc[returns.index[0], tickers]
    allocation = {t: weights[t] * start_value for t in tickers}
    shares = {t: allocation[t] / initial_prices[t] for t in tickers}
    history = []
    current_shares = shares.copy()

    for i, date in enumerate(returns.index):
        current_values = {t: prices.loc[date, t] * current_shares[t] for t in tickers}
        total_value = sum(current_values.values())
        history.append(total_value)

        if (i + 1) % rebalance_months == 0 and i != 0:
            for t in tickers:
                target_alloc = weights[t] * total_value
                current_shares[t] = target_alloc / prices.loc[date, t]

    return pd.Series(history, index=returns.index)

opt1_series = simulate_portfolio(opt1_weights, returns, rebalance_months=6, start_value=10000.0)
opt2_series = simulate_portfolio(opt2_weights, returns, rebalance_months=6, start_value=10000.0)

def summary_stats(series):
    total_return = series.iloc[-1] / series.iloc[0] - 1.0
    months = len(series)
    years = months / 12.0
    cagr = (series.iloc[-1] / series.iloc[0]) ** (1.0 / years) - 1.0 if years > 0 else np.nan
    roll_max = series.cummax()
    drawdown = (series - roll_max) / roll_max
    max_dd = drawdown.min()
    return {"ending_value": series.iloc[-1], "total_return": total_return, "cagr": cagr, "max_drawdown": max_dd}

s1 = summary_stats(opt1_series)
s2 = summary_stats(opt2_series)

plt.figure(figsize=(10,6))
plt.plot(opt1_series, label="Option 1 — Equity basket (90%) + Short bonds (10%)")
plt.plot(opt2_series, label="Option 2 — Dalio All-Weather")
title_ = "Portfolio Growth (Semi-Annual Rebalance) — Real Data" if not use_synthetic else "Portfolio Growth (Semi-Annual Rebalance) — Simulated / Fallback Data"
plt.title(title_)
plt.xlabel("Date", fontsize=14)
plt.ylabel("Portfolio Value (USD)", fontsize=14)
plt.legend(fontsize=16)
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nOption 1 summary:", s1)
print("Option 2 summary:", s2)

if use_synthetic:
    print("\nNOTE: The chart above uses synthetic simulated price data because live data could not be fetched in this environment. "
          "Run locally with yfinance installed to fetch real historical prices.")