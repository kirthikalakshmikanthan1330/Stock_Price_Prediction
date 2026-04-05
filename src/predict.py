import numpy as np


def make_prediction(model, X, scaler):
    """Predict on X and inverse-transform back to original price scale."""
    predicted_scaled = model.predict(X, verbose=0)
    # scaler may have been fitted on multiple features; inverse_transform needs same shape
    n_features = scaler.n_features_in_
    if n_features > 1:
        pad = np.zeros((len(predicted_scaled), n_features - 1))
        predicted_full = np.hstack([predicted_scaled, pad])
        predicted = scaler.inverse_transform(predicted_full)[:, 0:1]
    else:
        predicted = scaler.inverse_transform(predicted_scaled)
    return predicted


def predict_next_n_days(model, last_sequence, scaler, n_days=7):
    """
    Predict next n_days prices iteratively using the last known sequence.
    last_sequence shape: (time_step, n_features)
    """
    predictions = []
    seq = last_sequence.copy()

    for _ in range(n_days):
        inp = seq.reshape(1, seq.shape[0], seq.shape[1])
        pred_scaled = model.predict(inp, verbose=0)[0, 0]
        predictions.append(pred_scaled)

        # Roll: drop oldest, append new prediction
        new_row = seq[-1].copy()
        new_row[0] = pred_scaled
        seq = np.vstack([seq[1:], new_row])

    # Inverse transform
    predictions = np.array(predictions).reshape(-1, 1)
    n_features = scaler.n_features_in_
    if n_features > 1:
        pad = np.zeros((len(predictions), n_features - 1))
        predictions_full = np.hstack([predictions, pad])
        predictions_inv = scaler.inverse_transform(predictions_full)[:, 0]
    else:
        predictions_inv = scaler.inverse_transform(predictions).flatten()

    return predictions_inv
