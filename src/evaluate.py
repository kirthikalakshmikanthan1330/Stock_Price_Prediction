import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def evaluate_model(real, predicted):
    """
    Comprehensive evaluation: MSE, RMSE, MAE, MAPE, R2.
    Returns a dict with all metrics.
    """
    real = real.flatten()
    predicted = predicted.flatten()

    mse = mean_squared_error(real, predicted)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(real, predicted)
    mape = np.mean(np.abs((real - predicted) / (real + 1e-8))) * 100
    r2 = r2_score(real, predicted)

    metrics = {
        'MSE': round(mse, 4),
        'RMSE': round(rmse, 4),
        'MAE': round(mae, 4),
        'MAPE': round(mape, 4),
        'R2': round(r2, 4)
    }

    for k, v in metrics.items():
        print(f"  {k}: {v}")

    return metrics
