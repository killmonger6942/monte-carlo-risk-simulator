import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# --- 1. CONFIGURATION ---
ticker = 'AAPL'
start_date = (datetime.now() - timedelta(days=365*3)).strftime('%Y-%m-%d')
end_date = datetime.now().strftime('%Y-%m-%d')

time_horizon = 252   # Forecast next 1 year
simulations = 1000   # Generate 1000 possible futures

print(f"--- STARTING SIMULATION FOR {ticker} ---")
print(f"1. Downloading data from {start_date} to {end_date}...")

# --- 2. GET DATA ---
# progress=False hides the loading bar to keep output clean
data = yf.download(ticker, start=start_date, end=end_date, progress=False)

# CLEANUP: Handle different yfinance versions
# We want a single column of numbers, not a DataFrame
if 'Adj Close' in data.columns:
    data = data['Adj Close']
elif 'Close' in data.columns:
    data = data['Close']

# CRITICAL FIX: Ensure 'data' is a Series, not a 1-column DataFrame
if isinstance(data, pd.DataFrame):
    data = data.iloc[:, 0]

if data.empty:
    print("Error: No data found. Check your internet or ticker symbol.")
    exit()

# --- 3. CALCULATE METRICS ---
print("2. Calculating Volatility and Drift...")
# Convert to log returns
log_returns = np.log(1 + data.pct_change()).dropna()

# FORCE CONVERSION TO RAW NUMBERS (Fixes the ValueError)
# We use .item() to turn a Pandas Series into a simple Python Float
u = log_returns.mean()
if isinstance(u, pd.Series): u = u.item()

var = log_returns.var()
if isinstance(var, pd.Series): var = var.item()

stdev = log_returns.std()
if isinstance(stdev, pd.Series): stdev = stdev.item()

drift = u - (0.5 * var)

# --- 4. RUN MONTE CARLO ---
print(f"3. Running {simulations} simulations...")

# Create random shocks
daily_shocks = np.random.normal(0, 1, (time_horizon, simulations))

# Calculate daily returns using raw float values
daily_returns = np.exp(drift + stdev * daily_shocks)

# Set up price paths
price_paths = np.zeros_like(daily_returns)
last_price = data.iloc[-1]
# Ensure last_price is a float, not a Series
if isinstance(last_price, pd.Series): 
    last_price = last_price.item()
    
price_paths[0] = last_price

# Loop through days
for t in range(1, time_horizon):
    price_paths[t] = price_paths[t-1] * daily_returns[t]

# --- 5. ANALYZE RESULTS ---
print("4. Analyzing Risk...")
final_prices = price_paths[-1]
expected_price = round(np.mean(final_prices), 2)
var_95 = round(np.percentile(final_prices, 5), 2) 

print(f"\n--- RESULTS FOR {ticker} ---")
print(f"Starting Price: ${round(last_price, 2)}")
print(f"Expected Price (1 Year): ${expected_price}")
print(f"Risk Assessment (VaR 95%):")
print(f"There is a 95% chance the price will stay ABOVE ${var_95}")

# --- 6. VISUALIZE ---
plt.figure(figsize=(10,6))
plt.plot(price_paths)
plt.title(f'Monte Carlo Simulation: {ticker} (1000 Future Paths)')
plt.xlabel('Days into Future')
plt.ylabel('Price ($)')
plt.show()
