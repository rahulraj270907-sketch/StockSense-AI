"""Tests that prove the features are correct and contain no future information."""

import numpy as np
import pandas as pd

from config import DATA_PROCESSED_DIR, STOCKS, TRAIN_RATIO
from features import FEATURE_COLUMNS, add_features, build_dataset, chronological_split


def check_stock(name: str) -> bool:
    clean_path = DATA_PROCESSED_DIR / f"{name}_clean.csv"
    if not clean_path.exists():
        print(f"[MISSING] {clean_path}")
        return False

    clean_df = pd.read_csv(clean_path, index_col="Date", parse_dates=True)
    dataset = build_dataset(clean_df)
    ok = True

    # Test 1: no missing values anywhere in the dataset
    if dataset.isna().sum().sum() == 0:
        print("  [PASS] No missing values in the dataset")
    else:
        print("  [FAIL] Dataset contains missing values")
        ok = False

    # Test 2: dates are strictly increasing (chronological order)
    if dataset.index.is_monotonic_increasing and dataset.index.is_unique:
        print("  [PASS] Dates are sorted and unique")
    else:
        print("  [FAIL] Dates are not sorted or not unique")
        ok = False

    # Test 3: target_close really equals the NEXT row's close in the clean data
    expected_next = clean_df["Close"].shift(-1).loc[dataset.index]
    if np.allclose(dataset["target_close"].values, expected_next.values):
        print("  [PASS] target_close equals the next trading day's close")
    else:
        print("  [FAIL] target_close does not match the next day's close")
        ok = False

    # Test 4: LEAKAGE TEST. Features computed using only the first part of the
    # data must be identical to features computed using ALL the data.
    # If any feature used future data, these would differ.
    cut = min(1500, len(clean_df) // 2)
    features_partial = add_features(clean_df.iloc[:cut])[FEATURE_COLUMNS]
    features_full = add_features(clean_df)[FEATURE_COLUMNS].loc[features_partial.index]
    if np.allclose(features_partial.values, features_full.values, equal_nan=True):
        print("  [PASS] Leakage test: features do not depend on future data")
    else:
        print("  [FAIL] Leakage test: some features use future data!")
        ok = False

    # Test 5: train period ends before test period begins
    train, test = chronological_split(dataset, TRAIN_RATIO)
    if train.index.max() < test.index.min():
        print("  [PASS] Train data is entirely older than test data")
    else:
        print("  [FAIL] Train and test periods overlap")
        ok = False

    # Test 6: latest-day file exists for the dashboard
    latest_path = DATA_PROCESSED_DIR / f"{name}_latest.csv"
    if latest_path.exists():
        print("  [PASS] Latest-day feature file exists")
    else:
        print("  [FAIL] Missing latest-day file. Run src/prepare_dataset.py")
        ok = False

    return ok


def main() -> None:
    results = {}
    for name in STOCKS:
        print(f"\n===== {name} =====")
        results[name] = check_stock(name)

    print("\n" + "=" * 30)
    if all(results.values()):
        print("ALL TESTS PASSED. Day 3 is complete.")
    else:
        failed = [name for name, passed in results.items() if not passed]
        print(f"FAILED for: {failed}. Fix these before moving on.")


if __name__ == "__main__":
    main()