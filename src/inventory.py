import numpy as np
from scipy.stats import norm

def inventory_policy(forecast, resid_std, on_hand, lead_time, service=0.95):
    z = norm.ppf(service)

    mu_L = np.mean(forecast[:lead_time]) * lead_time
    sigma_L = resid_std * (lead_time ** 0.5)

    safety_stock = z * sigma_L
    reorder_point = mu_L + safety_stock

    order_qty = max(0, reorder_point - on_hand)

    return {
        "Safety Stock": safety_stock,
        "Reorder Point": reorder_point,
        "Order Quantity": order_qty
    }