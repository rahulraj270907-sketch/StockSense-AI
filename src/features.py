"""Feature engineering: technical indicators, targets and chronological split.

Rule used everywhere in this file: the features on day t use ONLY data
from day t and earlier. Targets describe day t+1.
"""

import pandas as pd

# The exact columns the models will use as inputs (X)
FEATURE_COLUMNS = [
    "Open", "High", "Low", "Close", "Volume",
    "daily_return",
    "ma_5", "ma_10", "ma_20",
    "ema_12", "ema_26",
    "rsi_14",
    "volatility_10", "volatility_20",
    "close_lag_1", "close_lag_2", "close_lag_3", "close_lag_5",
]

# What we want to predict (y)
TARGET_COLUMNS = ["target_close", "target_return", "target_direction"]


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder's method), a value between 0 and 100."""
    change = close.diff()
    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)

    # Wilder smoothing = exponential average with alpha = 1/period
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.where(avg_loss != 0, 100.0)  # no losses at all -> RSI is 100
    rsi[avg_gain.isna() | avg_loss.isna()] = float("nan")  # warm-up period
    return rsi


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add technical indicators. Uses only past and present data in each row."""
    out = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    close = out["Close"]

    # Daily return: today's percentage change versus yesterday
    out["daily_return"] = close.pct_change()

    # Simple moving averages (average of the last N closes, including today)
    out["ma_5"] = close.rolling(5).mean()
    out["ma_10"] = close.rolling(10).mean()
    out["ma_20"] = close.rolling(20).mean()

    # Exponential moving averages (recent days get more weight)
    out["ema_12"] = close.ewm(span=12, adjust=False).mean()
    out["ema_26"] = close.ewm(span=26, adjust=False).mean()

    # Momentum indicator
    out["rsi_14"] = compute_rsi(close, 14)

    # Rolling volatility: standard deviation of recent daily returns
    out["volatility_10"] = out["daily_return"].rolling(10).std()
    out["volatility_20"] = out["daily_return"].rolling(20).std()

    # Lagged closing prices: close from N days ago
    for lag in (1, 2, 3, 5):
        out[f"close_lag_{lag}"] = close.shift(lag)

    return out


def build_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Features + targets, with unusable rows removed.

    Removed rows:
      - the first ~20 days (indicators need history to be calculated)
      - the very last day (its 'tomorrow' is not known yet)
    """
    data = add_features(df)

    next_close = data["Close"].shift(-1)  # tomorrow's close (this is the TARGET only)
    data["target_close"] = next_close
    data["target_return"] = next_close / data["Close"] - 1
    data["target_direction"] = (next_close > data["Close"]).astype(int)  # 1 = UP, 0 = DOWN/flat

    # shift(-1) leaves NaN on the last row; astype(int) would turn that into 0,
    # so we remove rows where the target is unknown explicitly
    data = data.dropna(subset=["target_close"])
    data = data.dropna(subset=FEATURE_COLUMNS)

    return data[FEATURE_COLUMNS + TARGET_COLUMNS]


def chronological_split(data: pd.DataFrame, train_ratio: float):
    """Oldest rows go to train, newest to test. NEVER shuffled."""
    split_index = int(len(data) * train_ratio)
    return data.iloc[:split_index], data.iloc[split_index:]