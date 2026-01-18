"""Portfolio metrics calculation module."""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def calculate_portfolio_values(
    prices: pd.DataFrame, weights: dict[str, float]
) -> pd.Series:
    """
    Calculate portfolio value series from prices and weights.

    Args:
        prices: DataFrame of asset prices
        weights: Dict mapping ticker to weight (as decimal, e.g., 0.5 for 50%)

    Returns:
        Series of portfolio values normalized to 100
    """
    if prices.empty or not weights:
        return pd.Series()

    # Align weights with available price data
    available_tickers = [t for t in weights.keys() if t in prices.columns]
    if not available_tickers:
        return pd.Series()

    # Normalize weights to sum to 1 for available tickers
    weight_sum = sum(weights[t] for t in available_tickers)
    if weight_sum == 0:
        return pd.Series()

    normalized_weights = {t: weights[t] / weight_sum for t in available_tickers}

    # Calculate returns
    returns = prices[available_tickers].pct_change().dropna()

    # Portfolio returns = weighted sum of individual returns
    portfolio_returns = sum(
        returns[ticker] * weight for ticker, weight in normalized_weights.items()
    )

    # Convert to cumulative values starting at 100
    portfolio_values = (1 + portfolio_returns).cumprod() * 100

    return portfolio_values


def calculate_returns(values: pd.Series, benchmark: pd.Series = None) -> dict:
    """
    Calculate returns over various periods.

    Args:
        values: Portfolio value series
        benchmark: Optional benchmark series for comparison

    Returns:
        Dict with return metrics for different periods
    """
    if values.empty:
        return {}

    results = {}
    today = values.index[-1]

    periods = {
        "1M": 21,
        "3M": 63,
        "6M": 126,
        "1Y": 252,
    }

    # YTD calculation
    year_start = datetime(today.year, 1, 1)
    ytd_values = values[values.index >= year_start]
    if len(ytd_values) > 1:
        results["YTD"] = {
            "portfolio": (ytd_values.iloc[-1] / ytd_values.iloc[0] - 1) * 100
        }
        if benchmark is not None and not benchmark.empty:
            ytd_bench = benchmark[benchmark.index >= year_start]
            if len(ytd_bench) > 1:
                results["YTD"]["benchmark"] = (
                    ytd_bench.iloc[-1] / ytd_bench.iloc[0] - 1
                ) * 100

    # Standard periods
    for period_name, days in periods.items():
        if len(values) > days:
            port_return = (values.iloc[-1] / values.iloc[-days - 1] - 1) * 100
            results[period_name] = {"portfolio": port_return}

            if benchmark is not None and not benchmark.empty and len(benchmark) > days:
                bench_return = (
                    benchmark.iloc[-1] / benchmark.iloc[-days - 1] - 1
                ) * 100
                results[period_name]["benchmark"] = bench_return

    return results


def calculate_volatility(values: pd.Series, annualize: bool = True) -> float:
    """
    Calculate volatility (standard deviation of returns).

    Args:
        values: Portfolio value series
        annualize: Whether to annualize (multiply by sqrt(252))

    Returns:
        Volatility as percentage
    """
    if values.empty or len(values) < 2:
        return 0.0

    returns = values.pct_change().dropna()
    vol = returns.std()

    if annualize:
        vol *= np.sqrt(252)

    return vol * 100


def calculate_rolling_volatility(
    values: pd.Series, window: int = 30, annualize: bool = True
) -> pd.Series:
    """
    Calculate rolling volatility.

    Args:
        values: Portfolio value series
        window: Rolling window size in days
        annualize: Whether to annualize

    Returns:
        Series of rolling volatility values
    """
    if values.empty or len(values) < window:
        return pd.Series()

    returns = values.pct_change().dropna()
    rolling_vol = returns.rolling(window=window).std()

    if annualize:
        rolling_vol *= np.sqrt(252)

    return rolling_vol * 100


def calculate_sharpe_ratio(
    values: pd.Series, risk_free_rate: float = 0.05
) -> float:
    """
    Calculate Sharpe ratio.

    Args:
        values: Portfolio value series
        risk_free_rate: Annual risk-free rate (default 5%)

    Returns:
        Sharpe ratio
    """
    if values.empty or len(values) < 2:
        return 0.0

    returns = values.pct_change().dropna()

    # Annualized return
    total_return = values.iloc[-1] / values.iloc[0] - 1
    years = len(returns) / 252
    if years <= 0:
        return 0.0

    annual_return = (1 + total_return) ** (1 / years) - 1

    # Annualized volatility
    annual_vol = returns.std() * np.sqrt(252)

    if annual_vol == 0:
        return 0.0

    return (annual_return - risk_free_rate) / annual_vol


def calculate_sortino_ratio(
    values: pd.Series, risk_free_rate: float = 0.05
) -> float:
    """
    Calculate Sortino ratio (uses downside deviation only).

    Args:
        values: Portfolio value series
        risk_free_rate: Annual risk-free rate (default 5%)

    Returns:
        Sortino ratio
    """
    if values.empty or len(values) < 2:
        return 0.0

    returns = values.pct_change().dropna()

    # Annualized return
    total_return = values.iloc[-1] / values.iloc[0] - 1
    years = len(returns) / 252
    if years <= 0:
        return 0.0

    annual_return = (1 + total_return) ** (1 / years) - 1

    # Downside deviation (only negative returns)
    negative_returns = returns[returns < 0]
    if len(negative_returns) == 0:
        return float("inf") if annual_return > risk_free_rate else 0.0

    downside_dev = negative_returns.std() * np.sqrt(252)

    if downside_dev == 0:
        return 0.0

    return (annual_return - risk_free_rate) / downside_dev


def calculate_max_drawdown(values: pd.Series) -> dict:
    """
    Calculate maximum drawdown with dates.

    Args:
        values: Portfolio value series

    Returns:
        Dict with drawdown magnitude, peak date, and trough date
    """
    if values.empty or len(values) < 2:
        return {"magnitude": 0.0, "peak_date": None, "trough_date": None}

    # Calculate running maximum
    running_max = values.cummax()

    # Calculate drawdown series
    drawdown = (values - running_max) / running_max

    # Find maximum drawdown
    max_dd_idx = drawdown.idxmin()
    max_dd = drawdown.loc[max_dd_idx]

    # Find peak date (last time at running max before trough)
    peak_date = running_max[:max_dd_idx].idxmax()

    return {
        "magnitude": max_dd * 100,  # As percentage
        "peak_date": peak_date,
        "trough_date": max_dd_idx,
    }


def calculate_drawdown_series(values: pd.Series) -> pd.Series:
    """
    Calculate drawdown series for charting.

    Args:
        values: Portfolio value series

    Returns:
        Series of drawdown values as percentages
    """
    if values.empty:
        return pd.Series()

    running_max = values.cummax()
    drawdown = (values - running_max) / running_max * 100

    return drawdown


def calculate_beta_alpha(
    portfolio_values: pd.Series,
    benchmark_values: pd.Series,
    risk_free_rate: float = 0.05,
) -> dict:
    """
    Calculate beta and alpha vs benchmark.

    Args:
        portfolio_values: Portfolio value series
        benchmark_values: Benchmark value series
        risk_free_rate: Annual risk-free rate

    Returns:
        Dict with beta and alpha values
    """
    if portfolio_values.empty or benchmark_values.empty:
        return {"beta": 0.0, "alpha": 0.0}

    # Align dates
    common_dates = portfolio_values.index.intersection(benchmark_values.index)
    if len(common_dates) < 2:
        return {"beta": 0.0, "alpha": 0.0}

    port_aligned = portfolio_values.loc[common_dates]
    bench_aligned = benchmark_values.loc[common_dates]

    # Calculate returns
    port_returns = port_aligned.pct_change().dropna()
    bench_returns = bench_aligned.pct_change().dropna()

    # Align returns
    common_return_dates = port_returns.index.intersection(bench_returns.index)
    port_returns = port_returns.loc[common_return_dates]
    bench_returns = bench_returns.loc[common_return_dates]

    if len(port_returns) < 2:
        return {"beta": 0.0, "alpha": 0.0}

    # Calculate beta
    covariance = port_returns.cov(bench_returns)
    benchmark_var = bench_returns.var()

    if benchmark_var == 0:
        return {"beta": 0.0, "alpha": 0.0}

    beta = covariance / benchmark_var

    # Calculate alpha (annualized)
    daily_rf = risk_free_rate / 252
    excess_port_return = (port_returns - daily_rf).mean() * 252
    excess_bench_return = (bench_returns - daily_rf).mean() * 252

    alpha = excess_port_return - beta * excess_bench_return

    return {"beta": beta, "alpha": alpha * 100}  # Alpha as percentage
