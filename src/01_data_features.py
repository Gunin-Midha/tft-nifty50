"""
01_data_features.py
────────────────────
Data download and feature engineering for TFT.

Downloads 5 years of daily data for 20 Nifty50 stocks.
Computes three categories of features:

    1. Past observed (time-varying):
       - Returns: 1d, 5d, 21d log returns
       - Momentum: RSI, MACD, ROC
       - Volatility: ATR, Bollinger Band position, realized vol
       - Volume: OBV, volume ratio

    2. Known future (time-varying):
       - Day of week, month encodings
       - Days to next RBI meeting (approximate)

    3. Static covariates (per stock, constant):
       - Sector encoding
       - Market cap category (large/mid)

Target: 5-day forward log return (clipped at ±10%)
"""

import numpy as np
import pandas as pd
import yfinance as yf
import time
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
#  Universe — 20 Nifty50 stocks across sectors
# ─────────────────────────────────────────────

STOCKS = {
    # Banking
    "HDFCBANK.NS":  {"sector": 0, "mcap": 0},
    "ICICIBANK.NS": {"sector": 0, "mcap": 0},
    "KOTAKBANK.NS": {"sector": 0, "mcap": 0},
    "AXISBANK.NS":  {"sector": 0, "mcap": 1},
    # IT
    "TCS.NS":       {"sector": 1, "mcap": 0},
    "INFY.NS":      {"sector": 1, "mcap": 0},
    "WIPRO.NS":     {"sector": 1, "mcap": 1},
    "HCLTECH.NS":   {"sector": 1, "mcap": 1},
    # Energy
    "RELIANCE.NS":  {"sector": 2, "mcap": 0},
    "ONGC.NS":      {"sector": 2, "mcap": 1},
    "BPCL.NS":      {"sector": 2, "mcap": 1},
    # FMCG
    "HINDUNILVR.NS":{"sector": 3, "mcap": 0},
    "ITC.NS":       {"sector": 3, "mcap": 0},
    "NESTLEIND.NS": {"sector": 3, "mcap": 1},
    # Auto
    "MARUTI.NS":    {"sector": 4, "mcap": 0},
    "TATAMOTORS.NS":{"sector": 4, "mcap": 1},
    # Pharma
    "SUNPHARMA.NS": {"sector": 5, "mcap": 0},
    "DRREDDY.NS":   {"sector": 5, "mcap": 1},
    # Metals
    "TATASTEEL.NS": {"sector": 6, "mcap": 1},
    "JSWSTEEL.NS":  {"sector": 6, "mcap": 1},
}

START_DATE  = "2019-01-01"
END_DATE    = "2024-12-31"
FORECAST_HORIZON = 5   # predict 5-day forward return
LOOKBACK    = 60       # 60 days of history fed to model


# ─────────────────────────────────────────────
#  Technical Indicators
# ─────────────────────────────────────────────

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))


def compute_macd(series: pd.Series,
                 fast: int = 12, slow: int = 26, signal: int = 9) -> tuple:
    ema_fast   = series.ewm(span=fast, adjust=False).mean()
    ema_slow   = series.ewm(span=slow, adjust=False).mean()
    macd_line  = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram  = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_atr(high: pd.Series, low: pd.Series,
                close: pd.Series, period: int = 14) -> pd.Series:
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def compute_bollinger(series: pd.Series,
                      period: int = 20, n_std: float = 2.0) -> pd.Series:
    """Returns position of price within Bollinger Bands: 0=lower, 0.5=mid, 1=upper"""
    sma   = series.rolling(period).mean()
    std   = series.rolling(period).std()
    upper = sma + n_std * std
    lower = sma - n_std * std
    return (series - lower) / (upper - lower + 1e-9)


def compute_obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff()).fillna(0)
    obv       = (direction * volume).cumsum()
    # Normalise: z-score over rolling 60d window
    return (obv - obv.rolling(60).mean()) / (obv.rolling(60).std() + 1e-9)


# ─────────────────────────────────────────────
#  Known Future Features
# ─────────────────────────────────────────────

def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cyclical encoding of day-of-week and month."""
    dow = df.index.dayofweek
    mon = df.index.month
    df["dow_sin"] = np.sin(2 * np.pi * dow / 5)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 5)
    df["mon_sin"] = np.sin(2 * np.pi * mon / 12)
    df["mon_cos"] = np.cos(2 * np.pi * mon / 12)
    return df


# ─────────────────────────────────────────────
#  Per-Stock Feature Builder
# ─────────────────────────────────────────────

def build_features_for_stock(ticker: str,
                              raw: pd.DataFrame,
                              meta: dict) -> pd.DataFrame:
    """
    Build full feature set for one stock.
    raw: DataFrame with columns [Open, High, Low, Close, Volume]
    """
    df = pd.DataFrame(index=raw.index)

    close  = raw["Close"]
    high   = raw["High"]
    low    = raw["Low"]
    volume = raw["Volume"]

    # ── Returns (past observed) ───────────────────────────
    df["ret_1d"]  = np.log(close / close.shift(1))
    df["ret_5d"]  = np.log(close / close.shift(5))
    df["ret_21d"] = np.log(close / close.shift(21))

    # Z-score returns relative to recent history
    df["ret_1d_z"] = (df["ret_1d"] - df["ret_1d"].rolling(60).mean()) / \
                     (df["ret_1d"].rolling(60).std() + 1e-9)

    # ── Momentum indicators ───────────────────────────────
    df["rsi"]          = compute_rsi(close, 14)
    df["rsi_norm"]     = (df["rsi"] - 50) / 50      # normalise to [-1, 1]
    macd, sig, hist    = compute_macd(close)
    df["macd_hist"]    = hist / (close + 1e-9)       # normalise by price
    df["roc_5"]        = close.pct_change(5)
    df["roc_21"]       = close.pct_change(21)

    # ── Volatility indicators ─────────────────────────────
    df["atr_norm"]     = compute_atr(high, low, close, 14) / close
    df["bb_pos"]       = compute_bollinger(close, 20, 2.0)
    df["realized_vol"] = df["ret_1d"].rolling(21).std() * np.sqrt(252)

    # ── Volume indicators ─────────────────────────────────
    df["obv_norm"]     = compute_obv(close, volume)
    df["vol_ratio"]    = volume / (volume.rolling(20).mean() + 1e-9)
    df["vol_ratio_z"]  = (df["vol_ratio"] - 1.0).clip(-3, 3)

    # ── Trend ─────────────────────────────────────────────
    sma20 = close.rolling(20).mean()
    sma60 = close.rolling(60).mean()
    df["price_above_sma20"] = (close - sma20) / (sma20 + 1e-9)
    df["sma20_vs_sma60"]    = (sma20 - sma60) / (sma60 + 1e-9)

    # ── Calendar features (known future) ─────────────────
    df = add_calendar_features(df)

    # ── Static metadata ───────────────────────────────────
    df["sector"]  = meta["sector"]
    df["mcap"]    = meta["mcap"]
    df["ticker_id"] = list(STOCKS.keys()).index(ticker)

    # ── Target: 5-day forward log return ─────────────────
    df["target"] = np.log(close.shift(-FORECAST_HORIZON) / close)
    df["target"] = df["target"].clip(-0.10, 0.10)  # clip extreme moves

    # ── Ticker label ─────────────────────────────────────
    df["ticker"] = ticker

    return df.dropna()


# ─────────────────────────────────────────────
#  Download + Build Full Dataset
# ─────────────────────────────────────────────

def download_and_build(output_path: str = "data/features.parquet"):
    """
    Download all stocks, compute features, combine into one DataFrame.
    Saves to parquet for fast reloading.
    """
    print(f"Downloading {len(STOCKS)} stocks from {START_DATE} to {END_DATE}...")

    all_dfs = []
    failed  = []

    tickers_1 = list(STOCKS.keys())[:10]
    tickers_2 = list(STOCKS.keys())[10:]

    print("Downloading batch 1...")
    raw_1 = yf.download(tickers_1, start=START_DATE, end=END_DATE,
                        auto_adjust=True, progress=False, group_by='ticker')

    print("Waiting 30 seconds...")
    time.sleep(30)

    print("Downloading batch 2...")
    raw_2 = yf.download(tickers_2, start=START_DATE, end=END_DATE,
                        auto_adjust=True, progress=False, group_by='ticker')

    # Combine both
    raw_all = pd.concat([raw_1, raw_2], axis=1)

    for ticker, meta in STOCKS.items():
        try:
            raw = raw_all[ticker].dropna()

            if len(raw) < 252:
                print(f"  {ticker}: insufficient data ({len(raw)} rows), skip")
                failed.append(ticker)
                continue

            feat_df = build_features_for_stock(ticker, raw, meta)
            all_dfs.append(feat_df)
            print(f"  {ticker}: done ({len(feat_df)} rows)")

        except Exception as e:
            print(f"  {ticker}: ERROR {e}")
            failed.append(ticker)

    if not all_dfs:
        raise RuntimeError("No data downloaded successfully.")

    combined = pd.concat(all_dfs, axis=0).sort_index()
    combined.to_parquet(output_path)

    print(f"\nDataset saved to {output_path}")
    print(f"  Total rows:    {len(combined):,}")
    print(f"  Stocks:        {combined['ticker'].nunique()}")
    print(f"  Date range:    {combined.index.min().date()} → {combined.index.max().date()}")
    print(f"  Features:      {len(combined.columns)}")
    if failed:
        print(f"  Failed:        {failed}")

    return combined


FEATURE_COLS = [
    "ret_1d", "ret_5d", "ret_21d", "ret_1d_z",
    "rsi_norm", "macd_hist", "roc_5", "roc_21",
    "atr_norm", "bb_pos", "realized_vol",
    "obv_norm", "vol_ratio_z",
    "price_above_sma20", "sma20_vs_sma60",
]

FUTURE_COLS  = ["dow_sin", "dow_cos", "mon_sin", "mon_cos"]
STATIC_COLS  = ["sector", "mcap", "ticker_id"]
TARGET_COL   = "target"


if __name__ == "__main__":
    df = download_and_build("data/features.parquet")
    print("\nSample rows:")
    print(df[FEATURE_COLS + [TARGET_COL]].tail(3))
