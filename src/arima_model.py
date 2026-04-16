from statsmodels.tsa.arima.model import ARIMA

def train_arima(df):
    df = df.sort_values("date")

    series = df["qty_sold"]

    # ARIMA model (simple version)
    model = ARIMA(series, order=(5,1,0))
    model_fit = model.fit()

    # Forecast next 30 steps
    forecast = model_fit.forecast(steps=30)

    return model_fit, forecast