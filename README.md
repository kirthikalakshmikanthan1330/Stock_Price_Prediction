<<<<<<< HEAD
# 📈 StockSeer AI — Stock Price Prediction with LSTM

A professional LSTM-based stock price prediction system with an eye-catching interactive dashboard.

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Download Fresh Data
```bash
python -c "from src.data_loader import download_dataset; download_dataset('AAPL')"
```

### 3. Train the Model
```bash
python main.py
```
This trains the LSTM, saves it to `models/lstm_model.h5`, and plots results.

### 4. Launch the Dashboard
```bash
streamlit run app/app.py
```

## 📁 Project Structure
```
stock_price_prediction/
├── app/
│   └── app.py              # Interactive Streamlit dashboard
├── data/
│   └── stock_data.csv      # Historical AAPL data (2015–2023)
├── models/
│   └── lstm_model.h5       # Pre-trained LSTM model
├── src/
│   ├── data_loader.py      # CSV loading with yfinance format support
│   ├── preprocess.py       # Scaling and feature selection
│   ├── sequence.py         # Sliding window sequence creation
│   ├── model.py            # LSTM architecture with BatchNorm
│   ├── train.py            # Training with EarlyStopping + LR scheduler
│   ├── predict.py          # Inference + multi-day forecasting
│   └── evaluate.py         # MSE, RMSE, MAE, MAPE, R²
├── main.py                 # End-to-end training pipeline
└── requirements.txt
```

## ✅ Issues Fixed & Enhancements Made

### Bug Fixes
| # | Issue | Fix |
|---|-------|-----|
| 1 | **CSV parse error** — yfinance saves a 3-row multi-header; `pd.read_csv` read "Price/Ticker/Date" as data | `load_dataset()` auto-detects and skips the 3 header rows |
| 2 | **model.predict()** returned `y.shape[-1]` mismatch warning | Removed off-by-one `len(data) - time_step - 1` → `len(data) - time_step` |
| 3 | **No train/validation split** — model evaluated on training data | Proper 80/20 split; validation data in EarlyStopping |
| 4 | **Incomplete metrics** — only MSE shown | Added RMSE, MAE, MAPE, R² |
| 5 | **Model path hard-coded** as `"models/lstm_model.h5"` — breaks when running from `app/` | Resolved with `os.path.abspath(__file__)` |
| 6 | **train.py** had no callbacks; model overfit in 10 epochs | EarlyStopping + ReduceLROnPlateau added; default 50 epochs |
| 7 | **model.py** had only 2 LSTM layers with no BatchNormalization | Added 3-layer LSTM + BatchNorm + Dense(32) for better generalisation |
| 8 | **sequence.py** off-by-one (`-1` in loop) caused last data point to be lost | Fixed loop range |
| 9 | **predict.py** didn't handle multi-feature scalers | Padding logic for n_features > 1 |
| 10 | **No future forecasting** — only tested on seen data | `predict_next_n_days()` added for iterative multi-day forecast |

### Dashboard Enhancements
- Candlestick / Line price chart with volume and RSI indicator
- Moving averages (MA20, MA50, MA200)
- Actual vs Predicted chart with error band
- 7-day forecast cards + chart with confidence cone
- Residual analysis plots
- Raw data & forecast table viewer
- Dark terminal-style UI with Plotly interactive charts

## 📊 Model Architecture
```
LSTM(64, return_seq=True) → Dropout(0.2) → BatchNorm
LSTM(64, return_seq=True) → Dropout(0.2) → BatchNorm
LSTM(32)                  → Dropout(0.2)
Dense(32, relu) → Dense(1)
```
=======
# Stock_Price_Prediction
This project implements a deep learning-based approach for stock price prediction using Long Short-Term Memory (LSTM) networks. It fetches real-time stock data using the yfinance API, processes the data, and predicts the next day's stock price. The results are visualized through an interactive dashboard built with Streamlit and Plotly.
>>>>>>> e4e854cae6462e74ff2b2478758095c29160307a
