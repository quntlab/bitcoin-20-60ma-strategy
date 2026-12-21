# bitcoin-20-60ma-strategy
import yfinance as yf

df = yf.download("BTC-USD", start="2023-01-01",auto_adjust=True)

df.columns = df.columns.get_level_values(0)
(df.head())

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))

plt.plot(df.index, df["Close"], label="BTC-USD Close")

plt.title("Bitcoin Price (2023 - Present)")

plt.title("Price (USD)")
plt.legend()
plt.grid(True)

plt.show()

df["SMA20"] = df["Close"].rolling(20).mean()
df["SMA60"] = df["Close"].rolling(60).mean()
df["Signal"] = (df["SMA20"] > df["SMA60"]).astype(int)
df["Position"] = df["Signal"].shift(1).fillna(0)

plt.figure(figsize=(10,5))
plt.plot(df.index, df["Close"], label="BTC Close", alpha=0.5)
plt.plot(df.index, df["SMA20"], label="SMA 20")
plt.plot(df.index, df["SMA60"], label="SMA 60")
plt.ylabel("Price (USD)")
plt.legend()
plt.grid(True)
plt.show()

df["Market_Ret"] = df["Close"].pct_change().fillna(0)

df["Trade"] = df["Position"].diff().abs().fillna(0)

fee_rate = 0.001

df["Strategy_Ret"] = df["Position"] * df["Market_Ret"] - df["Trade"]*fee_rate
df["BuyHold_Equity"] = (1 + df["Market_Ret"]).cumprod()
df["Strategy_Equity"] = (1 + df["Strategy_Ret"]).cumprod()
df[["Close", "Position", "Trade", "BuyHold_Equity","Strategy_Equity"]].tail()

import numpy as np
def calc_metrics(equity, ret):
  total_ret = equity.iloc[-1] -1
  max_dd = (equity / equity.cummax() - 1).min()
  sharpe = (ret.mean() / ret.std()) * np.sqrt(365) if ret.std() != 0 else 0
  return total_ret, max_dd, sharpe
bh_ret, bh_dd,bh_sharpe = calc_metrics(df["BuyHold_Equity"], df["Market_Ret"])
st_ret, st_dd, st_sharpe = calc_metrics(df["Strategy_Equity"], df["Strategy_Ret"])

print(f"Buy and Hold -> 總報酬；{bh_ret:.2%}, 最大回測：{bh_dd: .2%}, Sharpe: {bh_sharpe: .2f}")
print(f"雙均線策略 -> 總報酬； {st_ret:.2%}, 最大回測：{st_dd:.2%}, Sharp: {st_sharpe:.2f}")

plt.figure(figsize=(10, 5))
plt.plot(df.index, df["BuyHold_Equity"], label="Buy and Hold (BTC)", alpha=0.7)
plt.plot(df.index, df["Strategy_Equity"], label="SMA 20/60 Strategy", linewidth=2)
plt.ylabel("Portfolio Value (Start = 1.0)")
plt.legend()
plt.grid(True)
plt.show()

from google.colab import drive
drive.mount('/content/drive')