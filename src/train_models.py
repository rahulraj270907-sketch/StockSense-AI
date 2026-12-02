"""Train baseline and ML models for every stock and evaluate on the test set."""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

from config import (
    DATA_PROCESSED_DIR,
    MODELS_DIR,
    PREDICTIONS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    STOCKS,
    TRAIN_RATIO,
)
from evaluation import compute_metrics
from features import FEATURE_COLUMNS, chronological_split

# Fixed hyperparameters (chosen in advance, NOT tuned on the test set)
MODEL_BUILDERS = {
    "LinearRegression": lambda: LinearRegression(),
    "RandomForest": lambda: RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    "XGBoost": lambda: XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
}

# "price"  -> model predicts tomorrow's close directly
# "return" -> model predicts tomorrow's % change; price = Close * (1 + return)
MODES = ("price", "return")


def load_features(name: str) -> pd.DataFrame:
    file_path = DATA_PROCESSED_DIR / f"{name}_features.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"{file_path} not found. Run src/prepare_dataset.py first.")
    return pd.read_csv(file_path, index_col="Date", parse_dates=True)


def train_and_predict(model_name: str, mode: str, train: pd.DataFrame, test: pd.DataFrame):
    """Fit one model on the TRAIN set only, then predict closing prices for the TEST set."""
    x_train = train[FEATURE_COLUMNS]
    x_test = test[FEATURE_COLUMNS]
    y_train = train["target_close"] if mode == "price" else train["target_return"]

    model = MODEL_BUILDERS[model_name]()
    model.fit(x_train, y_train)
    raw_prediction = model.predict(x_test)

    if mode == "price":
        pred_close = raw_prediction
    else:
        pred_close = test["Close"].values * (1 + raw_prediction)

    return model, pred_close


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []

    for name in STOCKS:
        print(f"\n===== {name} =====")
        try:
            dataset = load_features(name)
        except FileNotFoundError as error:
            print(f"  SKIPPED: {error}")
            continue

        train, test = chronological_split(dataset, TRAIN_RATIO)
        print(f"  Train rows: {len(train)} | Test rows: {len(test)}")
        print(f"  Train: {train.index.min().date()} -> {train.index.max().date()}")
        print(f"  Test : {test.index.min().date()} -> {test.index.max().date()}")

        actual_close = test["target_close"].values
        prev_close = test["Close"].values

        # Predictions table (used for charts on Day 6)
        predictions = pd.DataFrame(
            {"prev_close": prev_close, "actual_close": actual_close}, index=test.index
        )

        stock_results = []

        # --- Baseline 1: persistence (tomorrow's close = today's close) ---
        predictions["Persistence"] = prev_close
        row = {"stock": name, "model": "Persistence"}
        row.update(compute_metrics(actual_close, prev_close, prev_close))
        stock_results.append(row)

        # --- Baseline 2 (reference only): always predict UP ---
        always_up_accuracy = round((test["target_direction"] == 1).mean() * 100, 2)
        stock_results.append({
            "stock": name,
            "model": "AlwaysUP_reference",
            "directional_accuracy_%": always_up_accuracy,
        })

        # --- Machine learning models ---
        for model_name in MODEL_BUILDERS:
            for mode in MODES:
                key = f"{model_name}_{mode}"
                model, pred_close = train_and_predict(model_name, mode, train, test)

                # Safety checks
                assert len(pred_close) == len(test), "Prediction length mismatch"
                assert not pd.isna(pred_close).any(), "NaN in predictions"

                joblib.dump(model, MODELS_DIR / f"{name}_{key}.joblib")
                predictions[key] = pred_close

                row = {"stock": name, "model": key}
                row.update(compute_metrics(actual_close, pred_close, prev_close))
                stock_results.append(row)
                print(f"  Trained {key}")

        # How much better (+) or worse (-) than persistence, based on MAE
        baseline_mae = next(r["MAE"] for r in stock_results if r["model"] == "Persistence")
        for row in stock_results:
            if "MAE" in row:
                row["MAE_vs_persistence_%"] = round(
                    (baseline_mae - row["MAE"]) / baseline_mae * 100, 2
                )

        predictions.to_csv(PREDICTIONS_DIR / f"{name}_predictions.csv")
        all_results.extend(stock_results)

    if not all_results:
        print("Nothing trained. Run src/prepare_dataset.py first.")
        return

    results = pd.DataFrame(all_results)
    results_path = REPORTS_DIR / "model_results.csv"
    results.to_csv(results_path, index=False)

    print("\n===== RESULTS PER STOCK =====")
    print(results.to_string(index=False))

    summary = (
        results.groupby("model")[["MAPE_%", "directional_accuracy_%", "MAE_vs_persistence_%"]]
        .mean()
        .round(3)
    )
    print("\n===== AVERAGE ACROSS STOCKS =====")
    print(summary.to_string())

    print(f"\nResults saved -> {results_path}")
    print(f"Models saved  -> {MODELS_DIR}")
    print(f"Predictions   -> {PREDICTIONS_DIR}")


if __name__ == "__main__":
    main()