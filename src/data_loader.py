import yfinance as yf
import pandas as pd
import os


def download_dataset(ticker='AAPL', start='2015-01-01', end='2024-12-31', save_path='data/stock_data.csv'):
    """Download stock data from yfinance and save to CSV."""
    try:
        print(f"Downloading {ticker} data from {start} to {end}...")
        data = yf.download(ticker, start=start, end=end, progress=False)
        if data.empty:
            raise ValueError(f"No data downloaded for ticker: {ticker}")
        data.to_csv(save_path)
        print(f"Dataset saved to {save_path} ({len(data)} rows)")
        return data
    except Exception as e:
        print(f"Download failed: {e}")
        return None


def load_dataset(filepath='data/stock_data.csv'):
    """
    Load and clean the CSV dataset.
    Handles the yfinance multi-level header format:
      Row 0: Price, Close, High, Low, Open, Volume
      Row 1: Ticker, AAPL, AAPL, ...
      Row 2: Date, (empty)...
      Row 3+: actual data
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found: {filepath}")

    # Peek at first row to detect format
    peek = pd.read_csv(filepath, nrows=3, header=None)
    first_cell = str(peek.iloc[0, 0]).strip().lower()

    if first_cell == 'price':
        # yfinance multi-header format — skip first 3 rows, assign column names
        df = pd.read_csv(
            filepath,
            skiprows=3,
            header=None,
            names=['Date', 'Close', 'High', 'Low', 'Open', 'Volume']
        )
    else:
        df = pd.read_csv(filepath)
        df.columns = [c.strip() for c in df.columns]

    if 'Date' not in df.columns:
        df = df.reset_index()
        df.rename(columns={df.columns[0]: 'Date'}, inplace=True)

    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['Date'])
    df = df.sort_values('Date').reset_index(drop=True)

    for col in ['Close', 'Open', 'High', 'Low', 'Volume']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.dropna(subset=['Close'])
    print(f"Loaded {len(df)} rows from {filepath}")
    return df
