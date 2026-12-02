"""StockSense AI: interactive Streamlit dashboard.

Reads files created by the earlier scripts. It does no training.
Run from the project root with:  streamlit run app\\app.py
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Make the src/ folder importable (config.py, features.py, train_models.py)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import (  # noqa: E402
    DATA_PROCESSED_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    PREDICTIONS_DIR,
    REPORTS_DIR,
    STOCKS,
    TRANSACTION_COST,
)
from features import FEATURE_COLUMNS, add_features  # noqa: E402
from train_models import MODEL_BUILDERS, MODES  # noqa: E402

ML_MODEL_KEYS = [f"{model}_{mode}" for model in MODEL_BUILDERS for mode in MODES]
WINDOWS = {"6 months": 126, "1 year": 252, "3 years": 756, "5 years": 1260, "All data": None}
BACKTEST_METRICS = ["total_return_%", "annual_return_%", "annual_volatility_%",
                    "sharpe_ratio", "max_drawdown_%"]

st.set_page_config(page_title="StockSense AI", page_icon="📈", layout="wide")
st.markdown("<style>.block-container {padding-top: 1.8rem;}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------- loaders
@st.cache_data
def load_csv(path: str, date_index: bool = False) -> pd.DataFrame:
    if date_index:
        return pd.read_csv(path, index_col="Date", parse_dates=True)
    return pd.read_csv(path)


@st.cache_data
def load_selected_models() -> dict:
    with open(MODELS_DIR / "selected_models.json") as file:
        return json.load(file)


@st.cache_resource
def load_model(stock: str, model_key: str):
    return joblib.load(MODELS_DIR / f"{stock}_{model_key}.joblib")


def missing_files() -> list:
    """List every file the dashboard needs that does not exist yet."""
    needed = [
        MODELS_DIR / "selected_models.json",
        REPORTS_DIR / "model_results.csv",
        REPORTS_DIR / "validation_results.csv",
        REPORTS_DIR / "error_analysis.csv",
        REPORTS_DIR / "backtest_summary.csv",
    ]
    for name in STOCKS:
        needed += [
            DATA_PROCESSED_DIR / f"{name}_clean.csv",
            DATA_PROCESSED_DIR / f"{name}_latest.csv",
            PREDICTIONS_DIR / f"{name}_predictions.csv",
            PREDICTIONS_DIR / f"{name}_backtest.csv",
        ]
        needed += [MODELS_DIR / f"{name}_{key}.joblib" for key in ML_MODEL_KEYS]
    return [str(path.relative_to(PROJECT_ROOT)) for path in needed if not path.exists()]


def rupees(value: float) -> str:
    return f"₹{value:,.2f}"


def predict_next_close(stock: str, model_key: str, latest: pd.DataFrame) -> float:
    """Next-day closing price from one saved model, using the latest day's features."""
    model = load_model(stock, model_key)
    raw = float(model.predict(latest[FEATURE_COLUMNS])[0])
    last_close = float(latest["Close"].iloc[0])
    if model_key.endswith("_price"):
        return raw  # model predicts the price directly
    return last_close * (1 + raw)  # model predicts the % change


def show(fig) -> None:
    st.pyplot(fig)
    plt.close(fig)


# ---------------------------------------------------------------- charts
def chart_price_volume(clean: pd.DataFrame, rows) -> plt.Figure:
    data = clean[["Close", "Volume"]].copy()
    data["MA 50"] = data["Close"].rolling(50).mean()
    data["MA 200"] = data["Close"].rolling(200).mean()
    data = data.tail(rows) if rows else data

    fig, (ax_p, ax_v) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 1]})
    ax_p.plot(data.index, data["Close"], label="Close", linewidth=1.2)
    ax_p.plot(data.index, data["MA 50"], label="50-day average", linewidth=1)
    ax_p.plot(data.index, data["MA 200"], label="200-day average", linewidth=1)
    ax_p.set_ylabel("Price (INR)")
    ax_p.legend()
    ax_p.grid(alpha=0.3)
    ax_v.bar(data.index, data["Volume"] / 1e6, width=1.0)
    ax_v.set_ylabel("Volume (millions)")
    ax_v.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def chart_indicators(clean: pd.DataFrame, rows) -> plt.Figure:
    data = add_features(clean)
    data = data.tail(rows) if rows else data

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1.3, 1.3]})
    axes[0].plot(data.index, data["Close"], label="Close", linewidth=1.2)
    axes[0].plot(data.index, data["ma_20"], label="MA 20", linewidth=1)
    axes[0].plot(data.index, data["ema_12"], label="EMA 12", linewidth=1)
    axes[0].plot(data.index, data["ema_26"], label="EMA 26", linewidth=1)
    axes[0].set_ylabel("Price (INR)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(data.index, data["rsi_14"], linewidth=1)
    axes[1].axhline(70, linestyle="--", linewidth=0.8)
    axes[1].axhline(30, linestyle="--", linewidth=0.8)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("RSI (14)")
    axes[1].grid(alpha=0.3)

    axes[2].plot(data.index, data["volatility_20"] * 100, linewidth=1)
    axes[2].set_ylabel("Volatility 20d (%)")
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    return fig


def chart_actual_vs_predicted(df: pd.DataFrame, model_key: str, last_n) -> plt.Figure:
    data = df.tail(last_n) if last_n else df
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.plot(data.index, data["actual_close"], label="Actual", linewidth=1.4,
            marker="o" if last_n else None, markersize=3)
    ax.plot(data.index, data[model_key], label=f"Predicted ({model_key})", linewidth=1.1,
            marker="o" if last_n else None, markersize=3)
    ax.plot(data.index, data["Persistence"], label="Persistence baseline",
            linestyle="--", linewidth=1)
    ax.set_ylabel("Next-day close (INR)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def chart_model_vs_baseline(table: pd.DataFrame) -> plt.Figure:
    ml = table[table["model"].isin(ML_MODEL_KEYS)].set_index("model").loc[ML_MODEL_KEYS]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(ml.index, ml["MAE_vs_persistence_%"])
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("MAE improvement vs persistence (%). Above 0 = beats baseline")
    ax.invert_yaxis()
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    return fig


def chart_backtest(result: pd.DataFrame, model_key: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(result.index, result["strategy_equity"], label=f"Model strategy ({model_key})")
    ax.plot(result.index, result["buy_hold_equity"], label="Buy and hold")
    ax.axhline(1, color="black", linewidth=0.8)
    ax.set_ylabel("Growth of 1 INR")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- start-up checks
st.title("📈 StockSense AI")
st.caption("Machine learning analysis of Indian NSE stocks. Educational project. "
           "Not investment advice.")

absent = missing_files()
if absent:
    st.error("Some required files are missing. Run the earlier scripts first "
             "(Days 1-6), then refresh this page.")
    st.code("\n".join(absent[:15]) + ("\n..." if len(absent) > 15 else ""))
    st.stop()

selected_models = load_selected_models()

# ---------------------------------------------------------------- sidebar
st.sidebar.title("StockSense AI")
stock = st.sidebar.selectbox("Select stock", list(STOCKS))
window_label = st.sidebar.selectbox("Chart history window", list(WINDOWS), index=2)
window_rows = WINDOWS[window_label]
selected_key = selected_models.get(stock, ML_MODEL_KEYS[0])
st.sidebar.markdown(f"**Model chosen on validation data:**  \n`{selected_key}`")
st.sidebar.caption("Models were trained on the older 80% of history. The newest 20% "
                   "is the test set used for the results shown here.")

# ---------------------------------------------------------------- data for this stock
clean = load_csv(str(DATA_PROCESSED_DIR / f"{stock}_clean.csv"), True)
latest = load_csv(str(DATA_PROCESSED_DIR / f"{stock}_latest.csv"), True)
predictions = load_csv(str(PREDICTIONS_DIR / f"{stock}_predictions.csv"), True)
backtest = load_csv(str(PREDICTIONS_DIR / f"{stock}_backtest.csv"), True)
results = load_csv(str(REPORTS_DIR / "model_results.csv"))
validation = load_csv(str(REPORTS_DIR / "validation_results.csv"))
error_analysis = load_csv(str(REPORTS_DIR / "error_analysis.csv")).set_index("stock")
backtest_summary = load_csv(str(REPORTS_DIR / "backtest_summary.csv")).set_index("stock")

stock_results = results[results["stock"] == stock]

# ---------------------------------------------------------------- header numbers
last_close = float(clean["Close"].iloc[-1])
prev_close = float(clean["Close"].iloc[-2])
year = clean["Close"].tail(252)

c1, c2, c3, c4 = st.columns(4)
c1.metric(f"{stock} last close", rupees(last_close),
          f"{(last_close / prev_close - 1) * 100:+.2f}% vs previous day")
c2.metric("52-week high", rupees(float(year.max())))
c3.metric("52-week low", rupees(float(year.min())))
c4.metric("Data up to", str(clean.index[-1].date()))

tab_price, tab_ind, tab_pred, tab_perf, tab_compare, tab_backtest = st.tabs([
    "Price & Volume", "Technical Indicators", "Next-Day Prediction",
    "Model Performance", "Model Comparison", "Backtest",
])

# ---------------------------------------------------------------- tab 1
with tab_price:
    st.subheader(f"{stock}: historical price and volume")
    show(chart_price_volume(clean, window_rows))
    st.caption("When the price sits above the 200-day average, the long-term trend is up.")

# ---------------------------------------------------------------- tab 2
with tab_ind:
    st.subheader(f"{stock}: technical indicators")
    show(chart_indicators(clean, window_rows))
    st.caption("RSI above 70 is traditionally 'overbought' and below 30 'oversold'. "
               "Here these are model inputs, not trading advice.")

# ---------------------------------------------------------------- tab 3
with tab_pred:
    st.subheader(f"{stock}: next trading day forecast")

    feature_date = latest.index[0]
    days_old = (pd.Timestamp.today().normalize() - feature_date).days
    if days_old > 5:
        st.warning(f"The latest data is from {feature_date.date()} ({days_old} days old). "
                   "To refresh it, run in PowerShell: `python src\\data_fetch.py`, then "
                   "`python src\\data_cleaning.py`, then `python src\\prepare_dataset.py`.")

    today_close = float(latest["Close"].iloc[0])
    pred_close = predict_next_close(stock, selected_key, latest)
    change_pct = (pred_close / today_close - 1) * 100
    going_up = pred_close > today_close

    p1, p2, p3 = st.columns(3)
    p1.metric(f"Last close ({feature_date.date()})", rupees(today_close))
    p2.metric("Predicted next-day close", rupees(pred_close), f"{change_pct:+.2f}%")
    with p3:
        st.markdown("**Predicted direction**")
        if going_up:
            st.success("UP ▲")
        else:
            st.error("DOWN ▼")

    # Typical size of the model's error, from the test set
    sel = stock_results[stock_results["model"] == selected_key].iloc[0]
    base = stock_results[stock_results["model"] == "Persistence"].iloc[0]
    st.info(
        f"**How much to trust this:** on the test period, `{selected_key}` had a typical "
        f"error (MAE) of {rupees(sel['MAE'])} per day ({sel['MAPE_%']:.2f}% of price) and "
        f"called the direction correctly {sel['directional_accuracy_%']:.1f}% of the time. "
        f"The 'tomorrow = today' baseline had an MAE of {rupees(base['MAE'])}. "
        "Treat the forecast as a model output with a wide margin of error, not as a signal."
    )

    st.markdown("#### All models, same input")
    rows = []
    for key in ML_MODEL_KEYS:
        value = predict_next_close(stock, key, latest)
        rows.append({
            "model": key + ("  (selected)" if key == selected_key else ""),
            "predicted_close": round(value, 2),
            "change_%": round((value / today_close - 1) * 100, 2),
            "direction": "UP" if value > today_close else "DOWN",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    st.caption("Models were trained on past data only and are not retrained on the most "
               "recent days. The next trading day is the next market session after the "
               "date above (weekends and NSE holidays are skipped).")

# ---------------------------------------------------------------- tab 4
with tab_perf:
    st.subheader(f"{stock}: actual vs predicted (test period)")

    choice = st.selectbox(
        "Model", ML_MODEL_KEYS, index=ML_MODEL_KEYS.index(selected_key),
        format_func=lambda key: key + ("  (selected)" if key == selected_key else ""),
    )
    span = st.radio("Show", ["Last 60 days", "Full test period"], horizontal=True)
    show(chart_actual_vs_predicted(predictions, choice, 60 if span == "Last 60 days" else None))

    row = stock_results[stock_results["model"] == choice].iloc[0]
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("MAE", rupees(row["MAE"]))
    m2.metric("RMSE", rupees(row["RMSE"]))
    m3.metric("R²", f"{row['R2']:.4f}")
    m4.metric("MAPE", f"{row['MAPE_%']:.2f}%")
    m5.metric("Directional accuracy", f"{row['directional_accuracy_%']:.1f}%")
    st.caption("R² is very high for every price model, even the baseline, because tomorrow's "
               "price is close to today's. Judge models against the baseline, not by R² alone.")

    always_up = stock_results[stock_results["model"] == "AlwaysUP_reference"]
    if not always_up.empty:
        st.caption(f"Reference: always guessing UP would have been right "
                   f"{always_up.iloc[0]['directional_accuracy_%']:.1f}% of days.")

    with st.expander(f"Error analysis for the selected model ({selected_key})"):
        if stock in error_analysis.index:
            st.dataframe(error_analysis.loc[[stock]].T)
        image_path = FIGURES_DIR / f"{stock}_error_analysis.png"
        if image_path.exists():
            st.image(str(image_path))

# ---------------------------------------------------------------- tab 5
with tab_compare:
    st.subheader(f"{stock}: model comparison")

    st.markdown("#### Test-set results (all models, reported for transparency)")
    columns = ["model", "MAE", "RMSE", "R2", "MAPE_%", "directional_accuracy_%",
               "MAE_vs_persistence_%"]
    st.dataframe(stock_results[columns].reset_index(drop=True), hide_index=True)
    show(chart_model_vs_baseline(stock_results))

    st.markdown("#### Validation results (used to choose the model)")
    val = validation[validation["stock"] == stock][
        ["model", "val_MAE", "val_persistence_MAE", "val_MAE_vs_persistence_%"]
    ]
    st.dataframe(val.reset_index(drop=True), hide_index=True)
    st.success(f"Model chosen on validation data: **{selected_key}**. "
               "The test set was never used to choose it.")

    with st.expander("Comparison charts for all stocks"):
        for image_name in ("model_comparison_mae.png", "model_comparison_direction.png"):
            image_path = FIGURES_DIR / image_name
            if image_path.exists():
                st.image(str(image_path))

# ---------------------------------------------------------------- tab 6
with tab_backtest:
    st.subheader(f"{stock}: simple historical backtest (test period)")
    st.write(
        "Rule: if the model predicts tomorrow's close above today's close, hold the stock; "
        f"otherwise stay in cash. A {TRANSACTION_COST * 100:.2f}% cost is charged on every "
        "position change. Compared with simply buying and holding."
    )
    show(chart_backtest(backtest, selected_key))

    if stock in backtest_summary.index:
        summary = backtest_summary.loc[stock]
        table = pd.DataFrame({
            "Model strategy": [summary[f"strategy_{metric}"] for metric in BACKTEST_METRICS],
            "Buy and hold": [summary[f"buyhold_{metric}"] for metric in BACKTEST_METRICS],
        }, index=BACKTEST_METRICS)
        st.dataframe(table)

        b1, b2, b3 = st.columns(3)
        b1.metric("Days invested", f"{summary['days_invested_%']:.1f}%")
        b2.metric("Number of trades", int(summary["number_of_trades"]))
        b3.metric("Win rate when invested", f"{summary['win_rate_when_invested_%']:.1f}%")

    with st.expander("Limitations of this backtest (please read)"):
        st.markdown(
            "- Short test period (about two years): luck can outweigh skill.\n"
            "- One train/test split, not walk-forward testing.\n"
            "- Simplified costs. Real brokerage, taxes and slippage differ.\n"
            "- Assumes trading at the exact closing price of the signal day.\n"
            "- Long-only, one stock at a time, no risk management.\n"
            "- Survivorship bias: these are large, successful companies.\n"
            "- Past performance does not predict future results."
        )

st.divider()
st.caption("StockSense AI is an educational machine learning project. Predictions are "
           "model outputs, not financial advice, and no profit is implied.")