import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

def evaluate_models(y_test, rf_pred, arima_forecast):

    # Align lengths (important)
    min_len = min(len(y_test), len(arima_forecast))

    y_true = y_test.values[:min_len]
    rf_pred = rf_pred[:min_len]
    arima_pred = arima_forecast[:min_len]

    # Metrics
    rf_mae = mean_absolute_error(y_true, rf_pred)
    arima_mae = mean_absolute_error(y_true, arima_pred)

    rf_rmse = np.sqrt(mean_squared_error(y_true, rf_pred))
    arima_rmse = np.sqrt(mean_squared_error(y_true, arima_pred))

    results = {
        "Random Forest MAE": rf_mae,
        "ARIMA MAE": arima_mae,
        "Random Forest RMSE": rf_rmse,
        "ARIMA RMSE": arima_rmse
    }

    return results