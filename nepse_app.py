"""NEPSE dashboard. Run:  python -m streamlit run nepse_app.py
Educational rule-based indicators only, not investment advice."""
from pathlib import Path

import pandas as pd
import streamlit as st

FOLDER = Path(__file__).parent / "data_repo/data/stock/adjusted"
DAYS = 230  # assumed NEPSE trading days per year


@st.cache_data
def load_all():
    data = {}
    for path in FOLDER.glob("*.csv"):
        df = pd.read_csv(path, parse_dates=["time"])
        df = df.drop_duplicates("time").sort_values("time").set_index("time")
        data[path.stem.replace("_adjusted", "")] = df[df["close"] > 0]
    return data


def rsi(close, n=14):
    diff = close.diff()
    gain = diff.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-diff.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss)


def analyse(df):
    c, year = df["close"], df["close"].iloc[-DAYS:]
    vol_base = df["volume"].iloc[-60:].mean()
    return {
        "close": c.iloc[-1],
        "return_1y_%": (year.iloc[-1] / year.iloc[0] - 1) * 100,
        "return_20d_%": (c.iloc[-1] / c.iloc[-21] - 1) * 100,
        "volume_ratio": df["volume"].iloc[-5:].mean() / vol_base if vol_base else 0,
        "rsi": rsi(c).iloc[-1],
        "sma20": c.iloc[-20:].mean(),
        "sma50": c.iloc[-50:].mean(),
        "sma200": c.iloc[-200:].mean(),
        "volatility_%": year.pct_change().std() * DAYS ** 0.5 * 100,
        "max_drawdown_%": (year / year.cummax() - 1).min() * 100,
    }


def signal(a):
    """Score four simple rules, each +1 or -1."""
    rules = [
        ("Price above 50-day average", a["close"] > a["sma50"]),
        ("20-day average above 50-day average", a["sma20"] > a["sma50"]),
        ("Price above 200-day average", a["close"] > a["sma200"]),
        ("RSI between 40 and 70", 40 <= a["rsi"] <= 70),
    ]
    score = sum(1 if ok else -1 for _, ok in rules)
    label = "BUY signal" if score >= 3 else "SELL signal" if score <= -2 else "HOLD / wait"
    vol = a["volatility_%"]
    risk = "Low" if vol < 25 else "Medium" if vol < 40 else "High"
    return label, risk, rules


st.set_page_config(page_title="NEPSE Dashboard", layout="wide")
st.title("NEPSE Dashboard")
st.warning("Educational rule-based indicators, not investment advice. Data is from an "
           "unofficial source and may include non-share instruments.")

data = load_all()
if not data:
    st.error("No data found. Put the data_repo folder next to this file.")
    st.stop()
latest = max(d.index.max() for d in data.values() if len(d))
active = {s: d for s, d in data.items()
          if len(d) >= DAYS and (latest - d.index[-1]).days <= 30}
table = pd.DataFrame({s: analyse(d) for s, d in active.items()}).T
table.index.name = "symbol"
st.caption(f"Data up to {latest:%d %B %Y} · {len(table)} symbols")

top, trend, one = st.tabs(["Highest returns", "Trending now", "Stock signal"])
with top:
    best = table.nlargest(15, "return_1y_%")
    st.subheader(f"Highest 1-year return: {best.index[0]} ({best['return_1y_%'].iloc[0]:.1f}%)")
    st.bar_chart(best["return_1y_%"], sort=False)
    st.dataframe(best[["close", "return_1y_%", "volatility_%", "max_drawdown_%"]].round(2))
with trend:
    st.write("Rising over 20 days, with 5-day volume above its 60-day average.")
    hot = table[(table["return_20d_%"] > 0) & (table["volume_ratio"] > 1)]
    st.dataframe(hot.nlargest(20, "return_20d_%")
                 [["close", "return_20d_%", "volume_ratio", "rsi"]].round(2))
with one:
    symbol = st.selectbox("Stock", list(table.index.sort_values()))
    a = table.loc[symbol]
    label, risk, rules = signal(a)
    cols = st.columns(4)
    cols[0].metric("Close (NPR)", f"{a['close']:,.1f}")
    cols[1].metric("Signal", label)
    cols[2].metric("Risk", risk, f"{a['volatility_%']:.0f}% volatility", delta_color="off")
    cols[3].metric("RSI", f"{a['rsi']:.0f}")
    for text, ok in rules:
        st.write("✅" if ok else "❌", text)
    c = active[symbol]["close"]
    chart = pd.DataFrame({"Close": c, "50-day": c.rolling(50).mean(),
                          "200-day": c.rolling(200).mean()}).iloc[-DAYS:]
    st.line_chart(chart)