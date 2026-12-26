"""Screen all NEPSE stocks: 1-year return, risk and trend.

Get data:  git clone --depth 1 https://github.com/menaceXnadin/nepse-historical-market-data-csv data_repo
Install:   pip install pandas matplotlib
Run:       python nepse_analysis.py
Educational analysis only, not investment advice.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

FOLDER = Path("data_repo/data/stock/adjusted")
DAYS = 230  # assumed NEPSE trading days per year


def load(path):
    df = pd.read_csv(path, parse_dates=["time"]).sort_values("time")
    df = df.drop_duplicates("time").set_index("time")
    return df["close"][df["close"] > 0]


prices = {p.stem.replace("_adjusted", ""): load(p) for p in FOLDER.glob("*.csv")}
if not prices:
    raise SystemExit("No data found. Clone the data repository first (see top of file).")
latest = max(s.index.max() for s in prices.values() if len(s))

rows = []
for symbol, s in prices.items():
    # skip new listings and stocks that stopped trading
    if len(s) < DAYS or (latest - s.index[-1]).days > 30:
        continue
    year = s.iloc[-DAYS:]
    returns = year.pct_change().dropna()
    rows.append({
        "symbol": symbol,
        "close": year.iloc[-1],
        "return_1y_pct": (year.iloc[-1] / year.iloc[0] - 1) * 100,
        "volatility_pct": returns.std() * DAYS ** 0.5 * 100,
        "max_drawdown_pct": (year / year.cummax() - 1).min() * 100,
        "above_200d_avg": year.iloc[-1] > s.iloc[-200:].mean(),
    })

table = pd.DataFrame(rows).sort_values("return_1y_pct", ascending=False).round(2)
Path("results").mkdir(exist_ok=True)
table.to_csv("results/screen.csv", index=False)

print(f"Data up to {latest:%Y-%m-%d}, {len(table)} symbols analysed")
print(f"Median 1-year return: {table['return_1y_pct'].median():.1f}%")
print(f"Above 200-day average: {table['above_200d_avg'].mean() * 100:.0f}%")
print("\nTop 10\n", table.head(10).to_string(index=False))
print("\nBottom 10\n", table.tail(10).to_string(index=False))

plt.figure(figsize=(9, 6))
plt.scatter(table["volatility_pct"], table["return_1y_pct"], s=12, color="black")
plt.xlabel("Annualised volatility (%)")
plt.ylabel("1-year return (%)")
plt.title(f"NEPSE risk and return, data up to {latest:%Y-%m-%d}")
plt.tight_layout()
plt.savefig("results/risk_return.png", dpi=150)