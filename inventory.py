
import numpy as np

def inventory_policy(forecast_next_days, sigma, on_hand, on_order=0.0,
                     service_z=1.645, lead_time=3, review_days=7):
    """forecast_next_days: daily forecasts starting tomorrow (len >= lead_time + review_days)."""
    f = np.asarray(forecast_next_days, float)
    ss = service_z * sigma * np.sqrt(review_days + lead_time)
    rop = f[:lead_time].sum() + ss
    target = f[:lead_time + review_days].sum() + ss
    position = on_hand + on_order
    qty = max(0.0, np.ceil(target - position))
    if on_hand < f[:lead_time].sum():
        status = "Stock-out risk"
    elif position > target + f[:review_days].sum():
        status = "Overstock"
    else:
        status = "OK"
    return {"safety_stock": ss, "reorder_point": rop, "order_up_to": target,
            "order_qty": qty, "status": status}
