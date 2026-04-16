import matplotlib.pyplot as plt


# ===============================
# 1. ML Prediction vs Actual
# ===============================
def plot_predictions(y_test, pred):
    plt.figure()
    plt.plot(y_test.values[:100], label="Actual")
    plt.plot(pred[:100], label="Predicted")
    plt.legend()
    plt.title("Actual vs Predicted Sales")
    plt.xlabel("Index")
    plt.ylabel("Sales")
    plt.savefig("outputs/prediction_vs_actual.png")
    plt.show()


# ===============================
# 2. ARIMA Forecast
# ===============================
def plot_arima_forecast(df, forecast):
    plt.figure()
    plt.plot(df["qty_sold"].values[-100:], label="History")

    future_index = range(len(df), len(df) + len(forecast))
    plt.plot(future_index, forecast, label="Forecast")

    plt.legend()
    plt.title("ARIMA Forecast")
    plt.xlabel("Time")
    plt.ylabel("Sales")
    plt.savefig("outputs/arima_forecast.png")
    plt.show()


# ===============================
# 3. Model Comparison
# ===============================
def plot_model_comparison(y_test, rf_pred, arima_pred):
    min_len = min(len(y_test), len(arima_pred))

    plt.figure()
    plt.plot(y_test.values[:min_len], label="Actual")
    plt.plot(rf_pred[:min_len], label="Random Forest")
    plt.plot(arima_pred[:min_len], label="ARIMA")

    plt.legend()
    plt.title("Model Comparison")
    plt.xlabel("Index")
    plt.ylabel("Sales")
    plt.savefig("outputs/model_comparison.png")
    plt.show()