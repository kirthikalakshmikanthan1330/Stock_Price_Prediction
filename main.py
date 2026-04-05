"""
Stock Price Prediction — Training Pipeline
Run this script to train and save the LSTM model.
Usage: python main.py
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

from src.data_loader import load_dataset
from src.preprocess import preprocess_data
from src.sequence import create_sequences
from src.model import build_model
from src.train import train_model
from src.predict import make_prediction, predict_next_n_days
from src.evaluate import evaluate_model

os.makedirs('models', exist_ok=True)
os.makedirs('data', exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────
FEATURE_COLS  = ['Close']          # Add 'Open','High','Low','Volume' for multi-feature
TIME_STEP     = 60
EPOCHS        = 50
BATCH_SIZE    = 32
MODEL_PATH    = 'models/lstm_model.h5'
DATA_PATH     = 'data/stock_data.csv'

# ── Step 1: Load & preprocess ─────────────────────────────────────────────────
print("\n[1/7] Loading and preprocessing data...")
scaled_data, scaler, df = preprocess_data(DATA_PATH, FEATURE_COLS)
print(f"  Data shape: {scaled_data.shape}")

# ── Step 2: Create sequences ──────────────────────────────────────────────────
print("\n[2/7] Creating sequences...")
X, y = create_sequences(scaled_data, TIME_STEP)
print(f"  X: {X.shape}, y: {y.shape}")

# ── Step 3: Train/test split ──────────────────────────────────────────────────
print("\n[3/7] Splitting data...")
split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]
print(f"  Train: {X_train.shape}, Test: {X_test.shape}")

# ── Step 4: Build model ───────────────────────────────────────────────────────
print("\n[4/7] Building model...")
n_features = X_train.shape[2]
model = build_model(TIME_STEP, n_features)

# ── Step 5: Train ─────────────────────────────────────────────────────────────
print("\n[5/7] Training model...")
model, history = train_model(model, X_train, y_train, EPOCHS, BATCH_SIZE)

# ── Step 6: Save ──────────────────────────────────────────────────────────────
print(f"\n[6/7] Saving model to {MODEL_PATH}...")
model.save(MODEL_PATH)
print("  Model saved!")

# ── Step 7: Evaluate ──────────────────────────────────────────────────────────
print("\n[7/7] Evaluating...")
predicted_test  = make_prediction(model, X_test, scaler)
real_test       = scaler.inverse_transform(
    np.hstack([y_test.reshape(-1,1), np.zeros((len(y_test), scaler.n_features_in_-1))])
)[:, 0:1] if scaler.n_features_in_ > 1 else scaler.inverse_transform(y_test.reshape(-1,1))

metrics = evaluate_model(real_test, predicted_test)

# ── Forecast next 7 days ─────────────────────────────────────────────────────
last_seq = scaled_data[-TIME_STEP:]
forecast = predict_next_n_days(model, last_seq, scaler, n_days=7)
print("\nNext 7-day forecast:")
for i, p in enumerate(forecast, 1):
    print(f"  Day +{i}: ${p:.2f}")

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(real_test, label='Actual', color='#00d4ff')
axes[0].plot(predicted_test, label='Predicted', color='#ff6b35', linestyle='--')
axes[0].set_title('Actual vs Predicted (Test Set)')
axes[0].legend()
axes[0].set_xlabel('Time')
axes[0].set_ylabel('Price ($)')

axes[1].plot(history.history['loss'], label='Train Loss')
axes[1].plot(history.history['val_loss'], label='Val Loss')
axes[1].set_title('Training Loss')
axes[1].legend()
axes[1].set_xlabel('Epoch')

plt.tight_layout()
plt.savefig('models/training_results.png', dpi=150)
plt.show()
print("\nDone! Results saved to models/training_results.png")
