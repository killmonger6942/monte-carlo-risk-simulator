# monte-carlo-risk-simulator
A Python-based stochastic simulation engine for calculating Value at Risk (VaR).
# Monte Carlo Stock Price Simulator & Risk Engine

## Project Overview
This tool automates the calculation of **Value at Risk (VaR)** using Monte Carlo simulations. It utilizes **Geometric Brownian Motion (GBM)** to forecast 1,000 theoretical price paths for any S&P 500 asset, helping investors visualize volatility and quantify downside risk.

## Key Features
* **Automated Data Ingestion:** Fetches real-time historical data using the `yfinance` API.
* **Stochastic Modeling:** Simulates daily returns based on calculated Drift and Volatility (Standard Deviation).
* **Risk Metrics:** automatically calculates the 95% Confidence Interval (VaR) for position sizing.

## The Math
The simulation is based on the continuous-time stochastic process:
$$dS_t = \mu S_t dt + \sigma S_t dW_t$$

## Visual Output
![Simulation Result](result_graph.png)

## Technologies Used
* Python 3.10+
* NumPy (Matrix Algebra)
* Pandas (Data Manipulation)
* Matplotlib (Visualization)

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Run the script: `python monte_carlo.py`
