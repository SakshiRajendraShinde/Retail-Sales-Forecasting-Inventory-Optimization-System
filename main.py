import os

# Import modules
from src.data_preprocessing import load_data
from src.feature_engineering import create_features
from src.model import train_model
from src.inventory import inventory_policy
from src.eda import plot_sales_trend, plot_item_sales
from src.visualization import (
    plot_predictions,
    plot_arima_forecast,
    plot_model_comparison
)
from src.arima_model import train_arima
from src.model_comparison import evaluate_models

# ===============================
# STEP 1: Load Data
# ===============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(BASE_DIR, "data", "retail_data.csv")

print("Loading data...")
df = load_data(data_path)

# ===============================
# STEP 2: EDA (Exploratory Analysis)
# ===============================

print("Running EDA...")
plot_sales_trend(df)
plot_item_sales(df)

# ===============================
# STEP 3: Feature Engineering
# ===============================

print("Creating features...")
df_fe = create_features(df)

# ===============================
# STEP 4: Train ML Model (Random Forest)
# ===============================

print("Training Random Forest model...")
model, X_test, y_test, rf_pred = train_model(df_fe)

# ===============================
# STEP 5: Train ARIMA Model
# ===============================

print("Training ARIMA model...")
arima_model, arima_forecast = train_arima(df)

print("ARIMA Forecast Sample:", arima_forecast[:5])

# ===============================
# STEP 6: Model Comparison
# ===============================

print("\nComparing models...")
comparison = evaluate_models(y_test, rf_pred, arima_forecast)

for k, v in comparison.items():
    print(f"{k}: {v:.2f}")

# ===============================
# STEP 7: Visualization
# ===============================

print("Generating visualizations...")

# ML prediction vs actual
plot_predictions(y_test, rf_pred)

# ARIMA forecast
plot_arima_forecast(df, arima_forecast)

# Model comparison
plot_model_comparison(y_test, rf_pred, arima_forecast)

# ===============================
# STEP 8: Inventory Optimization
# ===============================

print("\nCalculating inventory recommendations...")

inventory_result = inventory_policy(
    forecast=rf_pred,
    resid_std=10,        # simplified assumption
    on_hand=100,
    lead_time=7
)

print("\nInventory Recommendation:")
for k, v in inventory_result.items():
    print(f"{k}: {v:.2f}")

# ===============================
# STEP 9: Save Output Summary
# ===============================

output_path = os.path.join(BASE_DIR, "outputs", "final_results.txt")

with open(output_path, "w") as f:
    f.write("=== MODEL COMPARISON ===\n")
    for k, v in comparison.items():
        f.write(f"{k}: {v:.2f}\n")

    f.write("\n=== INVENTORY RECOMMENDATION ===\n")
    for k, v in inventory_result.items():
        f.write(f"{k}: {v:.2f}\n")

print(f"\nResults saved to: {output_path}")

 

print("\n✅ Project Execution Completed Successfully!")