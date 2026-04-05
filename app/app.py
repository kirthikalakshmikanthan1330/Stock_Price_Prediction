import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ===============================
# CONFIG
# ===============================
st.set_page_config(layout="wide", page_title="AI Stock Prediction Dashboard")
st.markdown("""
    <style>
    .main-header {
        font-size: 1.8rem;
        font-weight: bold;
        margin-bottom: 0;
    }
    .price-header {
        font-size: 2.2rem;
        font-weight: bold;
        margin: 0;
    }
    .change-positive {
        color: #00ff00;
        font-size: 1.1rem;
    }
    .change-negative {
        color: #ff0000;
        font-size: 1.1rem;
    }
    .metric-box {
        background-color: #1e1e1e;
        padding: 15px;
        border-radius: 8px;
        text-align: center;
        margin: 5px;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #888;
        margin-bottom: 5px;
    }
    .metric-value {
        font-size: 1.1rem;
        font-weight: bold;
    }
    .time-button {
        background-color: #2e2e2e;
        padding: 5px 10px;
        border-radius: 5px;
        text-align: center;
        cursor: pointer;
    }
    </style>
""", unsafe_allow_html=True)

# ===============================
# LOAD MODEL
# ===============================
try:
    model = load_model("models/lstm_model.h5")
    model_loaded = True
except:
    st.warning("⚠️ Model not found. Predictions will be disabled.")
    model_loaded = False

# ===============================
# SIDEBAR
# ===============================
st.sidebar.title("📊 Controls")
ticker = st.sidebar.selectbox("Select Stock", ["AAPL", "GOOGL", "TSLA", "MSFT", "AMZN", "META"])
period = st.sidebar.selectbox("Select Range", ["1mo", "3mo", "6mo", "1y", "2y", "5y"])
predict_btn = st.sidebar.button("🔮 Predict Next Day", use_container_width=True)

# Stock name mapping
stock_names = {
    "AAPL": "Apple Inc",
    "GOOGL": "Alphabet Inc",
    "TSLA": "Tesla Inc",
    "MSFT": "Microsoft Corporation",
    "AMZN": "Amazon.com Inc",
    "META": "Meta Platforms Inc"
}

# ===============================
# MAIN LOGIC
# ===============================
if predict_btn:
    with st.spinner(f"Fetching {ticker} data..."):
        # Fetch data
        data = yf.download(ticker, period=period, progress=False)
        
        if data.empty:
            st.error("❌ No data found. Please check your internet connection.")
            st.stop()
        
        # Ensure we have required columns
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        data = data[required_cols].dropna()
        
        if len(data) < 10:
            st.error("❌ Not enough data. Please select a longer time range.")
            st.stop()
        
        # Extract data and convert to Python floats
        dates = data.index.tolist()
        open_prices = [float(x) for x in data['Open'].values]
        high_prices = [float(x) for x in data['High'].values]
        low_prices = [float(x) for x in data['Low'].values]
        close_prices = [float(x) for x in data['Close'].values]
        volumes = [int(x) for x in data['Volume'].values]
        
        # Current price data
        current_price = close_prices[-1]
        prev_price = close_prices[-2]
        price_change = current_price - prev_price
        price_change_percent = (price_change / prev_price) * 100
        
        # ===============================
        # HEADER SECTION
        # ===============================
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            st.markdown(f'<p class="main-header">{stock_names[ticker]} ({ticker})</p>', unsafe_allow_html=True)
        
        with col2:
            st.markdown(f'<p class="price-header">${current_price:.2f}</p>', unsafe_allow_html=True)
        
        with col3:
            change_color = "change-positive" if price_change > 0 else "change-negative"
            st.markdown(f'<p class="{change_color}">{price_change:+.2f} ({price_change_percent:+.2f}%) • Today</p>', unsafe_allow_html=True)
        
        # ===============================
        # TIME RANGE BUTTONS (Visual)
        # ===============================
        time_ranges = ["1D", "5D", "1M", "6M", "YTD", "1Y", "5Y", "MAX"]
        cols = st.columns(len(time_ranges))
        for i, range_btn in enumerate(time_ranges):
            with cols[i]:
                st.button(range_btn, use_container_width=True, key=f"time_{range_btn}")
        
        # ===============================
        # MAIN CHART
        # ===============================
        st.markdown("### 📈 Price Chart")
        
        # Create figure with proper data
        fig = go.Figure()
        
        # Add line chart for close prices
        fig.add_trace(go.Scatter(
            x=dates,
            y=close_prices,
            mode='lines',
            name='Close Price',
            line=dict(color="#608460", width=2),
            fill='tozeroy',
            fillcolor='rgba(0, 255, 0, 0.1)'
        ))
        
        # Update layout
        fig.update_layout(
            template="plotly_dark",
            height=500,
            margin=dict(l=50, r=50, t=30, b=30),
            xaxis=dict(
                title="Date",
                showgrid=True,
                gridcolor="rgba(255,255,255,0.1)",
                tickformat='%b %Y',
                tickangle=-45
            ),
            yaxis=dict(
                title="Price (USD)",
                showgrid=True,
                gridcolor="rgba(255,255,255,0.1)",
                tickprefix="$",
                tickformat='$,.2f'
            ),
            hovermode='x unified',
            hoverlabel=dict(bgcolor="black", font_size=12)
        )
        
        # Display chart
        st.plotly_chart(fig, use_container_width=True)
        
        # ===============================
        # METRICS SECTION
        # ===============================
        st.markdown("---")
        st.markdown("### 📊 Key Statistics")
        
        # Get additional company info
        stock = yf.Ticker(ticker)
        info = stock.info
        
        # First row of metrics - convert all numpy values to Python types
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Open", f"${float(open_prices[-1]):.2f}")
            st.metric("Volume", f"{int(volumes[-1]):,}")
        
        with col2:
            st.metric("Day Low", f"${float(low_prices[-1]):.2f}")
            market_cap = info.get('marketCap', 0)
            if market_cap and market_cap > 0:
                if market_cap > 1e12:
                    st.metric("Market Cap", f"${market_cap/1e12:.2f}T")
                else:
                    st.metric("Market Cap", f"${market_cap/1e9:.2f}B")
            else:
                st.metric("Market Cap", "N/A")
        
        with col3:
            st.metric("Day High", f"${float(high_prices[-1]):.2f}")
            eps = info.get('trailingEps', None)
            if eps is not None and eps > 0:
                st.metric("EPS (TTM)", f"${float(eps):.2f}")
            else:
                st.metric("EPS (TTM)", "N/A")
        
        with col4:
            # 52-week high/low
            if len(close_prices) >= 252:
                week_high = float(np.max(high_prices[-252:]))
                week_low = float(np.min(low_prices[-252:]))
            else:
                week_high = float(np.max(high_prices))
                week_low = float(np.min(low_prices))
            st.metric("52W High", f"${week_high:.2f}")
            pe_ratio = info.get('trailingPE', None)
            if pe_ratio is not None and pe_ratio > 0:
                st.metric("P/E Ratio", f"{float(pe_ratio):.2f}")
            else:
                st.metric("P/E Ratio", "N/A")
        
        # Second row of metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("52W Low", f"${week_low:.2f}")
            div_yield = info.get('dividendYield', None)
            if div_yield is not None and div_yield > 0:
                st.metric("Dividend Yield", f"{float(div_yield)*100:.2f}%")
            else:
                st.metric("Dividend Yield", "N/A")
        
        with col2:
            # Average volume (20 days)
            if len(volumes) >= 20:
                avg_vol = int(np.mean(volumes[-20:]))
            else:
                avg_vol = int(np.mean(volumes))
            st.metric("Avg Volume (20d)", f"{avg_vol:,}")
            beta = info.get('beta', None)
            if beta is not None and beta > 0:
                st.metric("Beta", f"{float(beta):.2f}")
            else:
                st.metric("Beta", "N/A")
        
        with col3:
            st.metric("Today's Range", f"${float(low_prices[-1]):.2f} - ${float(high_prices[-1]):.2f}")
            # 50-day moving average
            if len(close_prices) >= 50:
                ma_50 = float(np.mean(close_prices[-50:]))
                st.metric("50-Day MA", f"${ma_50:.2f}")
            else:
                ma_50 = float(np.mean(close_prices))
                st.metric("50-Day MA", f"${ma_50:.2f}")
        
        with col4:
            st.metric("52W Range", f"${week_low:.2f} - ${week_high:.2f}")
            # 200-day moving average
            if len(close_prices) >= 200:
                ma_200 = float(np.mean(close_prices[-200:]))
                st.metric("200-Day MA", f"${ma_200:.2f}")
            else:
                ma_200 = float(np.mean(close_prices))
                st.metric("200-Day MA", f"${ma_200:.2f}")
        
        # ===============================
        # PREDICTION SECTION
        # ===============================
        st.markdown("---")
        st.markdown("###  Price Prediction")
        
        if model_loaded and len(close_prices) >= 60:
            with st.spinner("Analyzing market patterns..."):
                # Prepare data for prediction
                scaler = MinMaxScaler()
                close_array = np.array(close_prices).reshape(-1, 1)
                scaled_data = scaler.fit_transform(close_array)
                
                # Get last 60 days
                last_60 = scaled_data[-60:].reshape(1, 60, 1)
                
                # Make prediction
                predicted_scaled = model.predict(last_60, verbose=0)
                predicted_price = float(scaler.inverse_transform(predicted_scaled)[0][0])
                
                # Calculate predicted change
                pred_change = predicted_price - current_price
                pred_percent = (pred_change / current_price) * 100
                pred_color = "green" if pred_change > 0 else "red"
                
                # Display prediction in a nice card
                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    st.markdown(f"""
                    <div style='background-color: #1e1e1e; padding: 25px; border-radius: 10px; text-align: center;'>
                        <p style='font-size: 1.1rem; color: #888; margin-bottom: 10px;'>Next Day Prediction</p>
                        <p style='font-size: 2.5rem; font-weight: bold; margin: 10px 0;'>${predicted_price:.2f}</p>
                        <p style='color: {pred_color}; font-size: 1.1rem; margin: 5px 0;'>
                            {pred_change:+.2f} ({pred_percent:+.2f}%)
                        </p>
                        <p style='color: #666; font-size: 0.8rem; margin-top: 15px;'>
                            Based on LSTM neural network model
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
        elif not model_loaded:
            st.warning("⚠️ AI model not loaded. Please ensure 'models/lstm_model.h5' exists.")
        else:
            st.warning(f"⚠️ Need at least 60 days of data for prediction. Currently have {len(close_prices)} days.")
        
        # ===============================
        # FOOTER
        # ===============================
        st.markdown("---")
        st.caption(f"📅 Data as of {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Source: Yahoo Finance")

else:
    # Welcome screen
    st.info("👈 **Get Started**: Select a stock from the sidebar and click 'Predict Next Day'")
    
    st.markdown("""
    ### ✨ Features:
    - 📈 **Real-time stock data** from Yahoo Finance
    - 🤖 **AI-powered price predictions** using LSTM neural networks
    - 📊 **Interactive charts** with zoom and hover capabilities
    - 📉 **Comprehensive metrics** including market cap, P/E ratio, and moving averages
    - 🎯 **52-week ranges** and volatility indicators
    
    ### 🚀 How to use:
    1. Select a stock from the dropdown menu
    2. Choose your desired time range (1 month to 5 years)
    3. Click "Predict Next Day" to generate analysis
    4. Explore the interactive chart and key metrics
    """)