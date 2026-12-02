"""Automated tests for the StockSense AI pipeline.

The first group uses synthetic data, so it needs no downloads.
The last group checks your real saved models and is skipped if they don't exist.
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from backtest import run_backtest
from config import DATA_PROCESSED_DIR, MODELS_DIR, TRANSACTION_COST
from evaluation import compute_metrics, directional_accuracy
from features import FEATURE_COLUMNS, add_features, build_dataset, chronological_split, compute_rsi


@pytest.fixture
def prices() -> pd.DataFrame:
    """400 days of fake but realistic-looking OHLCV data."""
    rng = np.random.default_rng(0)
    n = 400
    close = 100 * np.cumprod(1 + rng.normal(0.0004, 0.012, n))
    index = pd.bdate_range("2020-01-01", periods=n, name="Date")
    return pd.DataFrame({
        "Open": close * (1 + rng.normal(0, 0.002, n)),
        "High": close * 1.01,
        "Low": close * 0.99,
        "Close": close,
        "Volume": rng.integers(1_000_000, 5_000_000, n).astype(float),
    }, index=index)


# ---------------------------------------------------------------- features
def test_features_do_not_use_future_data(prices):
    """Features built from the first 250 days must equal the same rows built from all days."""
    cut = 250
    partial = add_features(prices.iloc[:cut])[FEATURE_COLUMNS]
    full = add_features(prices)[FEATURE_COLUMNS].iloc[:cut]
    assert np.allclose(partial.values, full.values, equal_nan=True)


def test_target_close_is_next_days_close(prices):
    data = build_dataset(prices)
    expected = prices["Close"].shift(-1).loc[data.index]
    assert np.allclose(data["target_close"].values, expected.values)


def test_last_day_is_excluded_because_tomorrow_is_unknown(prices):
    data = build_dataset(prices)
    assert data.index.max() < prices.index.max()


def test_direction_target_matches_prices(prices):
    data = build_dataset(prices)
    expected = (data["target_close"] > data["Close"]).astype(int)
    assert (expected == data["target_direction"]).all()


def test_dataset_has_no_missing_values(prices):
    assert build_dataset(prices).isna().sum().sum() == 0


def test_rsi_stays_between_0_and_100(prices):
    rsi = compute_rsi(prices["Close"]).dropna()
    assert ((rsi >= 0) & (rsi <= 100)).all()


# ---------------------------------------------------------------- split
def test_chronological_split_never_overlaps(prices):
    data = build_dataset(prices)
    train, test = chronological_split(data, 0.8)
    assert train.index.max() < test.index.min()
    assert len(train) + len(test) == len(data)
    assert len(train) == int(len(data) * 0.8)


# ---------------------------------------------------------------- metrics
def test_perfect_predictions_give_perfect_metrics():
    actual = np.array([101.0, 99.0, 103.0, 102.0])
    prev = np.array([100.0, 101.0, 99.0, 103.0])
    metrics = compute_metrics(actual, actual, prev)
    assert metrics["MAE"] == 0
    assert metrics["RMSE"] == 0
    assert metrics["R2"] == pytest.approx(1.0)
    assert metrics["directional_accuracy_%"] == 100


def test_directional_accuracy_known_example():
    # Day 1: actual UP, predicted UP (correct). Day 2: actual DOWN, predicted UP (wrong).
    result = directional_accuracy(
        actual_close=[101, 99], pred_close=[102, 101], prev_close=[100, 100]
    )
    assert result == pytest.approx(0.5)


# ---------------------------------------------------------------- backtest
def test_backtest_logic_and_costs():
    df = pd.DataFrame(
        {
            "prev_close": [100.0, 110.0],
            "actual_close": [110.0, 100.0],
            "Model": [105.0, 105.0],  # day 1: predicts UP (buy); day 2: predicts DOWN (sell)
        },
        index=pd.bdate_range("2024-01-01", periods=2),
    )
    result = run_backtest(df, "Model")

    assert list(result["position"]) == [1, 0]
    assert result["strategy_return"].iloc[0] == pytest.approx(0.10 - TRANSACTION_COST)
    assert result["strategy_return"].iloc[1] == pytest.approx(-TRANSACTION_COST)


# ---------------------------------------------------------------- real saved models
def test_saved_models_give_sensible_predictions():
    selected_path = MODELS_DIR / "selected_models.json"
    if not selected_path.exists():
        pytest.skip("selected_models.json not found. Run the pipeline first.")

    with open(selected_path) as file:
        selected = json.load(file)

    for stock, model_key in selected.items():
        model_path = MODELS_DIR / f"{stock}_{model_key}.joblib"
        latest_path = DATA_PROCESSED_DIR / f"{stock}_latest.csv"
        if not model_path.exists() or not latest_path.exists():
            pytest.skip(f"Files for {stock} not found.")

        latest = pd.read_csv(latest_path, index_col="Date", parse_dates=True)
        raw = model.predict(latest[FEATURE_COLUMNS]) if (model := joblib.load(model_path)) else None

        assert len(raw) == 1
        assert np.isfinite(raw).all()

        last_close = float(latest["Close"].iloc[0])
        predicted = float(raw[0]) if model_key.endswith("_price") else last_close * (1 + float(raw[0]))
        assert 0.5 * last_close < predicted < 1.5 * last_close, f"{stock}: implausible prediction"