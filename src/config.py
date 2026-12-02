"""Central configuration for StockSense AI."""

from pathlib import Path

# ---------- Paths ----------
# config.py lives in src/, so the project root is two levels up
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
REPORTS_DIR = PROJECT_ROOT / "reports"
PREDICTIONS_DIR = PROJECT_ROOT / "reports" / "predictions"

# ---------- Stocks ----------
# Display name -> Yahoo Finance ticker (NSE stocks end with .NS)
STOCKS = {
    "RELIANCE": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "INFY": "INFY.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
}

# ---------- Data download settings ----------
START_DATE = "2015-01-01"
END_DATE = None  # None means "up to the latest available date"

# ---------- Modelling settings ----------
# First 80% of days (oldest) are for training, last 20% (newest) for testing
TRAIN_RATIO = 0.8
# Inside the training period, the newest 20% is used as a validation set
# for choosing between models (the test set is never used for choosing)
VALIDATION_RATIO = 0.2
RANDOM_STATE = 42  # makes results repeatable

# ---------- Backtest settings ----------
# Cost charged each time the position changes (buy or sell): 0.1% = 0.001.
# This is a rough assumption for brokerage, taxes and slippage, not exact.
TRANSACTION_COST = 0.001
TRADING_DAYS_PER_YEAR = 252