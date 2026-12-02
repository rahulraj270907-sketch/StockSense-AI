"""Download historical NSE stock data from Yahoo Finance and save as CSV."""

import pandas as pd
import yfinance as yf

from config import DATA_RAW_DIR, END_DATE, START_DATE, STOCKS


def download_stock(name: str, ticker: str) -> pd.DataFrame:
    """Download daily OHLCV data for one stock."""
    df = yf.Ticker(ticker).history(
        start=START_DATE,
        end=END_DATE,
        interval="1d",
        auto_adjust=False,  # keep raw Close; Adj Close is kept as a separate column
    )

    if df.empty:
        raise ValueError(f"No data returned for {name} ({ticker}). Check your internet or the ticker.")

    # Yahoo returns a timezone-aware index; remove the timezone for simpler handling later
    df.index = df.index.tz_localize(None)
    df.index.name = "Date"

    return df


def main() -> None:
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)

    for name, ticker in STOCKS.items():
        print(f"Downloading {name} ({ticker}) ...")
        try:
            df = download_stock(name, ticker)
        except Exception as error:
            print(f"  FAILED: {error}")
            continue

        file_path = DATA_RAW_DIR / f"{name}.csv"
        df.to_csv(file_path)
        print(f"  Saved {len(df)} rows -> {file_path}")
        print(f"  Date range: {df.index.min().date()} to {df.index.max().date()}")

    print("\nDone.")


if __name__ == "__main__":
    main()