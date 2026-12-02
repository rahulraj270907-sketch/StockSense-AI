### Selected model per stock (chosen on validation data, scored on the test set)

| stock | selected_model | test_MAE | test_MAPE_% | test_directional_accuracy_% | test_MAE_vs_persistence_% |
|---|---|---|---|---|---|
| RELIANCE | LinearRegression_return | 13.38 | 0.989 | 52.31 | 0.24 |
| TCS | LinearRegression_return | 35.025 | 1.149 | 46.84 | -3.16 |
| INFY | LinearRegression_return | 18.793 | 1.296 | 52.31 | -0.56 |
| HDFCBANK | LinearRegression_return | 8.051 | 0.948 | 48.55 | -0.12 |
| ICICIBANK | LinearRegression_return | 12.295 | 0.909 | 49.74 | -0.77 |

### Average test results across the 5 stocks, all models

| model | MAPE_% | directional_accuracy_% | MAE_vs_persistence_% |
|---|---|---|---|
| LinearRegression_price | 1.121 | 50.392 | -7.542 |
| LinearRegression_return | 1.058 | 49.95 | -0.874 |
| Persistence | 1.048 | 51.828 | 0.0 |
| RandomForest_price | 4.2 | 50.8 | -356.742 |
| RandomForest_return | 1.24 | 50.12 | -21.864 |
| XGBoost_price | 4.282 | 50.154 | -370.832 |
| XGBoost_return | 1.406 | 49.506 | -40.234 |

Reference: always predicting UP would be right 48.2% of days on average.

### Backtest on the test period (model strategy vs buy and hold)

| stock | model | number_of_trades | strategy_total_return_% | buyhold_total_return_% | strategy_sharpe_ratio | buyhold_sharpe_ratio | strategy_max_drawdown_% | buyhold_max_drawdown_% |
|---|---|---|---|---|---|---|---|---|
| RELIANCE | LinearRegression_return | 84 | -1.34 | -9.36 | 0.07 | -0.08 | -19.48 | -27.28 |
| TCS | LinearRegression_return | 168 | -38.3 | -41.58 | -0.81 | -0.79 | -54.32 | -56.46 |
| INFY | LinearRegression_return | 247 | -34.44 | -37.55 | -0.71 | -0.58 | -48.73 | -50.73 |
| HDFCBANK | LinearRegression_return | 48 | -4.03 | 5.25 | -0.06 | 0.21 | -23.17 | -32.85 |
| ICICIBANK | LinearRegression_return | 30 | 34.18 | 33.78 | 0.79 | 0.74 | -17.81 | -18.99 |
