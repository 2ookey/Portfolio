"""
Portfolio Analytics Dashboard
A Streamlit app for analyzing portfolio performance vs benchmarks.
"""

import streamlit as st
import pandas as pd

from src.data import fetch_price_data, get_benchmark_data
from src.metrics import (
    calculate_returns,
    calculate_volatility,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
    calculate_max_drawdown,
    calculate_beta_alpha,
    calculate_portfolio_values,
)
from src.metrics.calculator import calculate_rolling_volatility, calculate_drawdown_series
from src.charts import (
    plot_equity_curve,
    plot_rolling_volatility,
    plot_drawdown,
    plot_correlation_heatmap,
)

# Page config
st.set_page_config(
    page_title="Portfolio Analytics",
    page_icon="📊",
    layout="wide",
)

st.title("Portfolio Analytics Dashboard")

# Initialize session state for holdings
if "holdings" not in st.session_state:
    st.session_state.holdings = {}

# Sidebar for portfolio input
st.sidebar.header("Portfolio Holdings")

# Add new holding form
with st.sidebar.form("add_holding"):
    ticker = st.text_input("Ticker Symbol", placeholder="e.g., AAPL").upper().strip()
    weight = st.number_input(
        "Weight (%)", min_value=0.0, max_value=100.0, value=10.0, step=1.0
    )
    submitted = st.form_submit_button("Add Holding")

    if submitted and ticker:
        st.session_state.holdings[ticker] = weight
        st.rerun()

# Display current holdings
if st.session_state.holdings:
    st.sidebar.subheader("Current Holdings")

    total_weight = sum(st.session_state.holdings.values())

    for t, w in list(st.session_state.holdings.items()):
        col1, col2 = st.sidebar.columns([3, 1])
        col1.write(f"{t}: {w:.1f}%")
        if col2.button("X", key=f"remove_{t}"):
            del st.session_state.holdings[t]
            st.rerun()

    st.sidebar.write(f"**Total: {total_weight:.1f}%**")

    if abs(total_weight - 100) > 0.01:
        st.sidebar.warning("Weights don't sum to 100%. They will be normalized.")

    if st.sidebar.button("Clear All"):
        st.session_state.holdings = {}
        st.rerun()

# Benchmark selection
st.sidebar.divider()
benchmark_ticker = st.sidebar.text_input("Benchmark", value="SPY").upper().strip()

# Main content
if not st.session_state.holdings:
    st.info(
        "Add holdings in the sidebar to get started. "
        "Enter ticker symbols (e.g., AAPL, MSFT, GOOGL) and their target weights."
    )
    st.stop()

# Fetch data
with st.spinner("Fetching market data..."):
    tickers = list(st.session_state.holdings.keys())
    prices = fetch_price_data(tickers)
    benchmark_prices = get_benchmark_data(benchmark_ticker)

if prices.empty:
    st.error("Could not fetch price data. Please check ticker symbols.")
    st.stop()

# Calculate portfolio values
weights = {t: w / 100 for t, w in st.session_state.holdings.items()}
portfolio_values = calculate_portfolio_values(prices, weights)

if portfolio_values.empty:
    st.error("Could not calculate portfolio values.")
    st.stop()

# Normalize benchmark to 100 for calculations
if not benchmark_prices.empty:
    common_dates = portfolio_values.index.intersection(benchmark_prices.index)
    benchmark_aligned = benchmark_prices.loc[common_dates]
    benchmark_normalized = benchmark_aligned / benchmark_aligned.iloc[0] * 100
else:
    benchmark_normalized = pd.Series()

# Calculate metrics
returns = calculate_returns(portfolio_values, benchmark_normalized)
volatility = calculate_volatility(portfolio_values)
sharpe = calculate_sharpe_ratio(portfolio_values)
sortino = calculate_sortino_ratio(portfolio_values)
max_dd = calculate_max_drawdown(portfolio_values)
beta_alpha = calculate_beta_alpha(portfolio_values, benchmark_normalized)

# Display metrics (stacked for mobile)
st.header("Performance Metrics")

# Returns table
st.subheader("Returns")
if returns:
    returns_data = []
    for period in ["1M", "3M", "6M", "YTD", "1Y"]:
        if period in returns:
            row = {"Period": period, "Portfolio": f"{returns[period]['portfolio']:.2f}%"}
            if "benchmark" in returns[period]:
                row[benchmark_ticker] = f"{returns[period]['benchmark']:.2f}%"
                diff = returns[period]["portfolio"] - returns[period]["benchmark"]
                row["Excess"] = f"{diff:+.2f}%"
            returns_data.append(row)

    if returns_data:
        st.dataframe(pd.DataFrame(returns_data), use_container_width=True, hide_index=True)

# Risk metrics
st.subheader("Risk Metrics")
risk_data = [
    {"Metric": "Annualized Volatility", "Value": f"{volatility:.2f}%"},
    {"Metric": "Sharpe Ratio (5% RF)", "Value": f"{sharpe:.2f}"},
    {"Metric": "Sortino Ratio (5% RF)", "Value": f"{sortino:.2f}"},
    {"Metric": "Max Drawdown", "Value": f"{max_dd['magnitude']:.2f}%"},
]
if max_dd["peak_date"]:
    risk_data.append(
        {
            "Metric": "Max DD Period",
            "Value": f"{max_dd['peak_date'].strftime('%Y-%m-%d')} to {max_dd['trough_date'].strftime('%Y-%m-%d')}",
        }
    )
st.dataframe(pd.DataFrame(risk_data), use_container_width=True, hide_index=True)

# Beta/Alpha
st.subheader(f"vs {benchmark_ticker}")
ba_data = [
    {"Metric": "Beta", "Value": f"{beta_alpha['beta']:.2f}"},
    {"Metric": "Alpha (annualized)", "Value": f"{beta_alpha['alpha']:.2f}%"},
]
st.dataframe(pd.DataFrame(ba_data), use_container_width=True, hide_index=True)

# Charts (stacked vertically for mobile)
st.header("Charts")

# Equity curve
st.plotly_chart(
    plot_equity_curve(portfolio_values, benchmark_prices, benchmark_ticker),
    use_container_width=True,
)

# Rolling volatility
portfolio_rolling_vol = calculate_rolling_volatility(portfolio_values)
benchmark_rolling_vol = None
if not benchmark_normalized.empty:
    benchmark_rolling_vol = calculate_rolling_volatility(benchmark_normalized)

st.plotly_chart(
    plot_rolling_volatility(portfolio_rolling_vol, benchmark_rolling_vol, benchmark_ticker),
    use_container_width=True,
)

# Drawdown chart
drawdown_series = calculate_drawdown_series(portfolio_values)
st.plotly_chart(plot_drawdown(drawdown_series), use_container_width=True)

# Correlation heatmap
st.plotly_chart(plot_correlation_heatmap(prices), use_container_width=True)

# Footer
st.divider()
st.caption(
    "Data provided by Yahoo Finance. Past performance does not guarantee future results."
)
