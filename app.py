import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(page_title="Stock Prediction Dashboard", layout="wide")

# ---------------- SIDEBAR ---------------- #

st.sidebar.title("👨‍💻 Developer")

st.sidebar.markdown("""
**Vedant Nachankar**

Aspiring Data Scientist & Data Analyst

**Skills**
- Python
- SQL
- Machine Learning

GitHub  
https://github.com/vedantnachankar856-sketch

LinkedIn  
https://www.linkedin.com/in/vedant-nachankar
""")

ticker = st.sidebar.text_input("Stock Ticker", "AAPL")
period = st.sidebar.selectbox("Select Period", ["6mo","1y","2y","5y"])

# ---------------- LOAD MODEL ---------------- #

model = joblib.load("aapl_stock_model.pkl")

features = ['Close','High','Low','Open','Volume','SMA_7','SMA_21']

# ---------------- LOAD DATA ---------------- #

@st.cache_data
def load_data(ticker, period):

    df = yf.download(ticker, period=period)

    if df.empty:
        return df

    df["SMA_7"] = df["Close"].rolling(7).mean()
    df["SMA_21"] = df["Close"].rolling(21).mean()

    df = df.dropna()

    return df

df = load_data(ticker, period)

# ---------------- ERROR CHECK ---------------- #

if df.empty:
    st.error("No stock data found. Check ticker symbol.")
    st.stop()

# ---------------- TITLE ---------------- #

st.title("📈 Stock Price Prediction Dashboard")

# ---------------- DATA TABLE ---------------- #

st.subheader("Latest Stock Data")

st.dataframe(df.tail())

# ---------------- CANDLESTICK CHART ---------------- #

st.subheader("📊 Stock Price Chart")

fig = go.Figure()

fig.add_trace(go.Candlestick(
    x=df.index,
    open=df['Open'],
    high=df['High'],
    low=df['Low'],
    close=df['Close'],
    name="Stock Price"
))

fig.add_trace(go.Scatter(
    x=df.index,
    y=df["SMA_7"],
    line=dict(color="blue"),
    name="SMA 7"
))

fig.add_trace(go.Scatter(
    x=df.index,
    y=df["SMA_21"],
    line=dict(color="orange"),
    name="SMA 21"
))

st.plotly_chart(fig, use_container_width=True)

# ---------------- FEATURES ---------------- #

X = df[features]

# ---------------- PREDICTION ---------------- #

predictions = model.predict(X)

df["Predicted"] = predictions

# ---------------- ACTUAL VS PREDICTED ---------------- #

st.subheader("📉 Actual vs Predicted Price")

fig2 = go.Figure()

fig2.add_trace(go.Scatter(
    x=df.index,
    y=df["Close"],
    name="Actual Price"
))

fig2.add_trace(go.Scatter(
    x=df.index,
    y=df["Predicted"],
    name="Predicted Price"
))

st.plotly_chart(fig2, use_container_width=True)

# ---------------- NEXT DAY PREDICTION ---------------- #

st.subheader("🔮 Next Day Prediction")

latest_data = X.tail(1)

next_price = model.predict(latest_data)[0]

st.metric("Predicted Next Day Price", f"${next_price:.2f}")
