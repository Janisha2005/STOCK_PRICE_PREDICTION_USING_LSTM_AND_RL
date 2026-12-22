from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from stable_baselines3 import PPO
from tensorflow.keras.models import load_model

ARTIFACTS = {
    "LSTM model": Path("lstm_stock_model.h5"),
    "Feature scaler": Path("scaler_x.pkl"),
    "Target scaler": Path("scaler_y.pkl"),
    "PPO policy": Path("ppo_stock_trading.zip"),
}
SEQUENCE_LENGTH = 60
FEATURE_COLUMNS = ["Open", "High", "Low", "SMA_10", "EMA_10"]
ACTION_LABELS = {0: "Hold", 1: "Buy", 2: "Sell"}

st.set_page_config(page_title="AAPL Stock Prediction + PPO Simulation", layout="centered")
st.title("AAPL Stock Price Prediction & Simulated Trading")
st.caption("Educational model inference only. This app does not execute trades or connect to a brokerage.")

missing_artifacts = [label for label, path in ARTIFACTS.items() if not path.is_file()]
if missing_artifacts:
    st.error("The trained model files required by this app are missing:")
    for label in missing_artifacts:
        st.write(f"- {label}: `{ARTIFACTS[label]}`")
    st.info("Run the training notebook from top to bottom to generate all four artifacts, then restart the app.")
    st.stop()


@st.cache_resource
def load_models():
    return (
        load_model(str(ARTIFACTS["LSTM model"])),
        joblib.load(ARTIFACTS["Feature scaler"]),
        joblib.load(ARTIFACTS["Target scaler"]),
        PPO.load(str(ARTIFACTS["PPO policy"])),
    )


@st.cache_data(ttl=3600)
def load_market_features():
    data = yf.download("AAPL", period="5y", auto_adjust=False, progress=False)
    if data.empty:
        raise RuntimeError("Yahoo Finance returned no AAPL price history.")

    if isinstance(data.columns, pd.MultiIndex):
        required = {"Open", "High", "Low", "Close"}
        for level in range(data.columns.nlevels):
            if required.issubset(set(data.columns.get_level_values(level))):
                data.columns = data.columns.get_level_values(level)
                break

    required = ["Open", "High", "Low", "Close"]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise RuntimeError(f"Yahoo Finance response is missing columns: {', '.join(missing)}")

    data = data.copy()
    data["SMA_10"] = data["Close"].rolling(window=10).mean()
    data["EMA_10"] = data["Close"].ewm(span=10, adjust=False).mean()
    data = data.dropna(subset=FEATURE_COLUMNS).copy()

    if len(data) < SEQUENCE_LENGTH:
        raise RuntimeError(f"At least {SEQUENCE_LENGTH} valid trading rows are required.")

    return data


try:
    lstm_model, scaler_x, scaler_y, ppo_model = load_models()
    market_data = load_market_features()
except Exception as error:
    st.error(f"Unable to load model inputs: {error}")
    st.stop()

latest = market_data.iloc[-1]
st.subheader("Enter the latest market features")
st.caption("Defaults are populated from the latest available AAPL data. Replace them with a consistent set of current values if needed.")

col1, col2 = st.columns(2)
with col1:
    open_val = st.number_input("Open", min_value=0.0, value=float(latest["Open"]), format="%.4f")
    high_val = st.number_input("High", min_value=0.0, value=float(latest["High"]), format="%.4f")
    low_val = st.number_input("Low", min_value=0.0, value=float(latest["Low"]), format="%.4f")
with col2:
    sma_10 = st.number_input("SMA 10", min_value=0.0, value=float(latest["SMA_10"]), format="%.4f")
    ema_10 = st.number_input("EMA 10", min_value=0.0, value=float(latest["EMA_10"]), format="%.4f")

if st.button("Predict and get simulated PPO action", type="primary"):
    input_features = np.array([[open_val, high_val, low_val, sma_10, ema_10]], dtype=np.float32)
    scaled_input = scaler_x.transform(input_features).astype(np.float32)

    # The notebook trains the LSTM on 60-row, five-feature sequences.
    sequence = scaler_x.transform(market_data[FEATURE_COLUMNS].tail(SEQUENCE_LENGTH)).astype(np.float32)
    sequence[-1] = scaled_input[0]
    lstm_input = sequence.reshape(1, SEQUENCE_LENGTH, len(FEATURE_COLUMNS))

    predicted_scaled = lstm_model.predict(lstm_input, verbose=0)
    predicted_close = float(scaler_y.inverse_transform(predicted_scaled.reshape(-1, 1))[0, 0])
    st.success(f"Predicted next closing price: ${predicted_close:,.2f}")

    # The notebook's PPO observation is the scaled Open/High/Low triplet.
    # Its action encoding is 0=Hold, 1=Buy, 2=Sell.
    ppo_observation = scaled_input[0, :3]
    if np.any((ppo_observation < 0) | (ppo_observation > 1)):
        st.warning(
            "The current Open/High/Low values fall outside the PPO training range. "
            "Treat this action as an out-of-distribution model output."
        )
    action, _ = ppo_model.predict(ppo_observation, deterministic=True)
    action_id = int(np.asarray(action).item())
    st.info(f"PPO simulated policy recommendation: **{ACTION_LABELS.get(action_id, 'Unknown')}**")

    st.caption(
        "The PPO output is a model action from a historical-data simulation. "
        "It is not a live trading signal, financial recommendation, or executed order."
    )
