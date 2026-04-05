import numpy as np


def create_sequences(data, time_step=60):
    """
    Create (X, y) sequences from scaled data.
    X shape: (samples, time_step, features)
    y shape: (samples,)  — always predicts first feature (Close)
    """
    X, y = [], []
    n_features = data.shape[1] if data.ndim > 1 else 1

    for i in range(len(data) - time_step):
        X.append(data[i: i + time_step])
        y.append(data[i + time_step, 0])  # predict Close (index 0)

    X = np.array(X)
    y = np.array(y)

    if X.ndim == 2:
        X = X.reshape(X.shape[0], X.shape[1], 1)

    return X, y
