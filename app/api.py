import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi import FastAPI
import numpy as np

from src.inventory import inventory_policy

app = FastAPI(title="Retail Forecast API")

@app.get("/")
def home():
    return {"message": "Retail Forecasting API is running"}

@app.post("/replenishment")
def get_replenishment(on_hand: int = 100, lead_time: int = 7):

    # Simulated forecast (replace with real model later)
    forecast = np.random.randint(20, 50, size=30)

    result = inventory_policy(
        forecast=forecast,
        resid_std=10,
        on_hand=on_hand,
        lead_time=lead_time
    )

    return {
        "forecast_sample": forecast[:5].tolist(),
        "inventory_decision": result
    }