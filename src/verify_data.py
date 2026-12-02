"""Check that the downloaded CSV files exist and look sensible."""

import pandas as pd

from config import DATA_RAW_DIR, STOCKS


def main() -> None:
    all_ok = True

    for name in STOCKS:
        file_path = DATA_RAW_DIR / f"{name}.csv"

        if not file_path.exists():
            print(f"[MISSING] {file_path}")
            all_ok = False
            continue

        df = pd.read_csv(file_path, index_col="Date", parse_dates=True)

        print(f"\n===== {name} =====")
        print(f"Rows: {len(df)}")
        print(f"Columns: {list(df.columns)}")
        print(f"Date range: {df.index.min().date()} to {df.index.max().date()}")
        print(f"Missing values per column:\n{df.isna().sum().to_string()}")
        print("Last 3 rows:")
        print(df[["Open", "High", "Low", "Close", "Volume"]].tail(3).to_string())

        if len(df) < 1000:
            print("[WARNING] Fewer than 1000 rows. Something may be wrong.")
            all_ok = False

    print("\nAll checks passed." if all_ok else "\nSome checks failed. See messages above.")


if __name__ == "__main__":
    main()