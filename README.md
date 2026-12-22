# AAPL Stock Price Prediction and Simulated Trading with LSTM + PPO

An educational time-series and reinforcement-learning prototype that combines an LSTM next-close forecast with a PPO policy that emits a simulated Hold, Buy, or Sell action.

## Project workflow

- **Market features:** downloads AAPL historical OHLC data and derives 10-day simple and exponential moving averages.
- **LSTM forecast:** uses a 60-row sequence of five scaled features (Open, High, Low, SMA-10, EMA-10) to estimate the next closing price.
- **PPO policy:** receives the scaled Open, High, and Low values and emits an action using the action encoding from the training environment: 0 = Hold, 1 = Buy, 2 = Sell.
- **Streamlit interface:** displays a forecast and a simulated policy recommendation. It does not execute trades.

## Training and evaluation

The notebook `Project.ipynb` contains the feature engineering, chronological train/test split, LSTM training, PPO training, and evaluation workflow.

The notebook now:
1. Fits the feature and target scalers on the training portion only.
2. Preserves chronological ordering for the LSTM train/test split.
3. Trains PPO on the training segment rather than the held-out test segment.
4. Saves the LSTM model, PPO policy, feature scaler, and target scaler.

The PPO environment remains a simplified educational simulation. Its observation contains market features but not the portfolio position, and its reward is based on scaled Open-price changes. It does not model transaction costs, slippage, liquidity, position sizing, or risk constraints. The policy output should not be interpreted as a validated trading strategy.

## Repository artefacts

After running the notebook from top to bottom, the app expects these files in the repository root:

- `lstm_stock_model.h5`
- `scaler_x.pkl`
- `scaler_y.pkl`
- `ppo_stock_trading.zip`

These generated artefacts are not committed to the repository. The Streamlit app checks for them and displays an actionable message if any are missing. Do not commit large generated model files unless their size, licensing, and Git storage strategy have been reviewed.

## Tech stack

Python, TensorFlow/Keras, Streamlit, NumPy, Pandas, yfinance, scikit-learn, Joblib, Matplotlib, Seaborn, OpenAI Gym, and Stable-Baselines3.

## Setup

Target environment: Python 3.10. The dependency file pins a legacy Gym / Stable-Baselines3 combination to match the notebook's four-value Gym `step()` API. The exact environment still needs to be installed and validated on a clean machine.

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade "pip==23.3.2" "setuptools<66" wheel
pip install -r Requirements.txt
```

Then:
1. Open `Project.ipynb` in Jupyter.
2. Run all cells in order to train the models and generate the four artefacts listed above.
3. Start the application:

```bash
streamlit run app.py
```

If Gym 0.21 fails to install on the selected Python/pip environment, do not silently upgrade Gym or Stable-Baselines3 independently. Their APIs must remain compatible with the notebook's custom environment, or the environment and saved policy must be migrated and retrained together.

## Current limitations

- Yahoo Finance is the historical data source; the app is not connected to a live brokerage or order execution API.
- The app's PPO action is a model output based on the current scaled market-feature observation. It is not a portfolio-aware, risk-managed execution decision.
- The notebook uses a simple historical simulation, not a walk-forward trading evaluation.
- Model artefacts are generated locally and are not included in this repository.
- The dependency pins and inference changes have not yet been validated by running the notebook and app end to end in a clean environment.

## Disclaimer

This is an academic simulation, not investment research, financial advice, or a trading system. Do not use its outputs to make real investment decisions.

## Author

Janisha S · [GitHub](https://github.com/Janisha2005) · [LinkedIn](https://www.linkedin.com/in/s-janisha) · [Portfolio](https://janisha2005.github.io/Janisha-S-Portfolio/)
