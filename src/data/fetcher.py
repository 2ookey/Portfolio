"""Data fetching module using yfinance with Streamlit caching."""

import pandas as pd
import yfinance as yf
import streamlit as st
from datetime import datetime, timedelta


@st.cache_data(ttl=3600)  # Cache for 1 hour
def fetch_price_data(tickers: list[str], period: str = "2y") -> pd.DataFrame:
    """
    Fetch adjusted close prices for multiple tickers.

    Args:
        tickers: List of ticker symbols
        period: Data period (default 2 years for calculations)

    Returns:
        DataFrame with adjusted close prices, indexed by date
    """
    if not tickers:
        return pd.DataFrame()

    try:
        data = yf.download(
            tickers,
            period=period,
            auto_adjust=True,
            progress=False,
        )

        # Handle single ticker case
        if len(tickers) == 1:
            if "Close" in data.columns:
                prices = data[["Close"]].copy()
                prices.columns = tickers
            else:
                prices = data["Close"].to_frame(tickers[0])
        else:
            prices = data["Close"].copy()

        # Drop rows with all NaN
        prices = prices.dropna(how="all")

        return prices

    except Exception as e:
        st.error(f"Error fetching data: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=3600)
def get_benchmark_data(benchmark: str = "SPY", period: str = "2y") -> pd.Series:
    """
    Fetch benchmark price data.

    Args:
        benchmark: Benchmark ticker symbol
        period: Data period

    Returns:
        Series of benchmark prices
    """
    try:
        data = yf.download(
            benchmark,
            period=period,
            auto_adjust=True,
            progress=False,
        )
        return data["Close"]
    except Exception as e:
        st.error(f"Error fetching benchmark data: {e}")
        return pd.Series()


def validate_ticker(ticker: str) -> bool:
    """Check if a ticker symbol is valid."""
    try:
        info = yf.Ticker(ticker).info
        return info.get("regularMarketPrice") is not None
    except Exception:
        return False
