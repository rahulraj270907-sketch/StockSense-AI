"""Clean raw stock data and save model-ready base files to data/processed/."""

import pandas as pd

from config import DATA_PROCESSED_DIR, DATA_RAW_DIR, PROJECT_ROOT, STOCKS

KEEP_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close"]

REPORTS_DIR = PROJECT_ROOT / "reports"


def load_raw(name: str) -> pd.DataFrame:
    """Load one raw CSV with the Date column as a datetime index."""
    file_path = DATA_RAW_DIR / f"{name}.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"{file_path} not found. Run src/data_fetch.py first.")
    return pd.read_csv(file_path, index_col="Date", parse_dates=True)


def clean_stock(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean one stock's data. Returns the cleaned DataFrame and a report dict."""
    report = {"rows_raw": len(df)}

    # 1. Keep only the columns we need
    df = df[KEEP_COLUMNS].copy()

    # 2. Sort by date (time-series must be in chronological order)
    df = df.sort_index()

    # 3. Remove duplicate dates, keeping the latest entry
    report["duplicate_dates"] = int(df.index.duplicated().sum())
    df = df[~df.index.duplicated(keep="last")]

    # 4. Prices can never be zero or negative: treat those as missing
    bad_prices = df[PRICE_COLUMNS] <= 0
    report["non_positive_prices"] = int(bad_prices.sum().sum())
    df[PRICE_COLUMNS] = df[PRICE_COLUMNS].mask(bad_prices)

    # 5. Drop rows where every price is missing (nothing useful in them)
    all_prices_missing = df[PRICE_COLUMNS].isna().all(axis=1)
    report["rows_all_prices_missing"] = int(all_prices_missing.sum())
    df = df[~all_prices_missing]

    # 6. Fill remaining gaps using ONLY past values (forward fill).
    #    We never use backward fill, because that would copy future prices
    #    into the past, which is data leakage.
    report["missing_values_before_fill"] = int(df.isna().sum().sum())
    df[PRICE_COLUMNS] = df[PRICE_COLUMNS].ffill()
    df["Volume"] = df["Volume"].fillna(0)

    # 7. Drop any rows still missing prices (only possible at the very start)
    df = df.dropna(subset=PRICE_COLUMNS)
    report["missing_values_after_fill"] = int(df.isna().sum().sum())

    # 8. Sanity checks (reported, not changed)
    report["high_below_low"] = int((df["High"] < df["Low"]).sum())
    report["zero_volume_days"] = int((df["Volume"] == 0).sum())
    daily_return = df["Close"].pct_change().abs()
    report["moves_over_20_percent"] = int((daily_return > 0.20).sum())

    report["rows_clean"] = len(df)
    report["start_date"] = str(df.index.min().date())
    report["end_date"] = str(df.index.max().date())

    return df, report


def main() -> None:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    all_reports = {}

    for name in STOCKS:
        print(f"Cleaning {name} ...")
        try:
            raw_df = load_raw(name)
        except FileNotFoundError as error:
            print(f"  SKIPPED: {error}")
            continue

        clean_df, report = clean_stock(raw_df)

        output_path = DATA_PROCESSED_DIR / f"{name}_clean.csv"
        clean_df.to_csv(output_path)
        print(f"  Saved {len(clean_df)} rows -> {output_path}")

        all_reports[name] = report

    if not all_reports:
        print("No stocks were cleaned. Check that data/raw/ has the CSV files.")
        return

    report_df = pd.DataFrame(all_reports).T
    report_path = REPORTS_DIR / "cleaning_report.csv"
    report_df.to_csv(report_path)

    print("\n===== CLEANING REPORT =====")
    print(report_df.to_string())
    print(f"\nReport saved -> {report_path}")


if __name__ == "__main__":
    main()