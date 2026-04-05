from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import os


def build_model(time_step, n_features=1, units=64):
    """
    Build an improved LSTM model with BatchNormalization and configurable units.
    """
    model = Sequential([
        LSTM(units, return_sequences=True, input_shape=(time_step, n_features)),
        Dropout(0.2),
        BatchNormalization(),

        LSTM(units, return_sequences=True),
        Dropout(0.2),
        BatchNormalization(),

        LSTM(units // 2),
        Dropout(0.2),

        Dense(32, activation='relu'),
        Dense(1)
    ])

    model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])
    model.summary()
    return model


def get_callbacks():
    return [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=1)
    ]


def load_or_build(model_path, time_step, n_features=1):
    """Load saved model or build a new one."""
    if os.path.exists(model_path):
        from tensorflow.keras.models import load_model
        print(f"Loading model from {model_path}")
        return load_model(model_path)
    print("Building new model...")
    return build_model(time_step, n_features)
