"""Plotly chart generation module for portfolio analytics."""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px


def plot_equity_curve(
    portfolio_values: pd.Series,
    benchmark_values: pd.Series = None,
    benchmark_name: str = "SPY",
) -> go.Figure:
    """
    Create equity curve chart comparing portfolio to benchmark.

    Args:
        portfolio_values: Portfolio values (normalized to 100)
        benchmark_values: Benchmark price series
        benchmark_name: Name for benchmark legend

    Returns:
        Plotly figure
    """
    fig = go.Figure()

    # Portfolio line
    fig.add_trace(
        go.Scatter(
            x=portfolio_values.index,
            y=portfolio_values.values,
            name="Portfolio",
            line=dict(color="#2E86AB", width=2),
            hovertemplate="%{x|%Y-%m-%d}<br>Value: %{y:.2f}<extra></extra>",
        )
    )

    # Benchmark line (normalized to 100)
    if benchmark_values is not None and not benchmark_values.empty:
        # Align benchmark to portfolio dates
        common_dates = portfolio_values.index.intersection(benchmark_values.index)
        if len(common_dates) > 0:
            bench_aligned = benchmark_values.loc[common_dates]
            bench_normalized = bench_aligned / bench_aligned.iloc[0] * 100

            fig.add_trace(
                go.Scatter(
                    x=bench_normalized.index,
                    y=bench_normalized.values,
                    name=benchmark_name,
                    line=dict(color="#A23B72", width=2, dash="dash"),
                    hovertemplate="%{x|%Y-%m-%d}<br>Value: %{y:.2f}<extra></extra>",
                )
            )

    fig.update_layout(
        title="Portfolio vs Benchmark (Normalized to 100)",
        xaxis_title="Date",
        yaxis_title="Value",
        hovermode="x unified",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        margin=dict(l=20, r=20, t=40, b=20),
        height=400,
    )

    return fig


def plot_rolling_volatility(
    portfolio_vol: pd.Series,
    benchmark_vol: pd.Series = None,
    benchmark_name: str = "SPY",
) -> go.Figure:
    """
    Create rolling volatility chart.

    Args:
        portfolio_vol: Portfolio rolling volatility series
        benchmark_vol: Benchmark rolling volatility series
        benchmark_name: Name for benchmark legend

    Returns:
        Plotly figure
    """
    fig = go.Figure()

    # Portfolio volatility
    fig.add_trace(
        go.Scatter(
            x=portfolio_vol.index,
            y=portfolio_vol.values,
            name="Portfolio",
            line=dict(color="#2E86AB", width=2),
            hovertemplate="%{x|%Y-%m-%d}<br>Volatility: %{y:.1f}%<extra></extra>",
        )
    )

    # Benchmark volatility
    if benchmark_vol is not None and not benchmark_vol.empty:
        fig.add_trace(
            go.Scatter(
                x=benchmark_vol.index,
                y=benchmark_vol.values,
                name=benchmark_name,
                line=dict(color="#A23B72", width=2, dash="dash"),
                hovertemplate="%{x|%Y-%m-%d}<br>Volatility: %{y:.1f}%<extra></extra>",
            )
        )

    fig.update_layout(
        title="30-Day Rolling Volatility (Annualized)",
        xaxis_title="Date",
        yaxis_title="Volatility (%)",
        hovermode="x unified",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        margin=dict(l=20, r=20, t=40, b=20),
        height=350,
    )

    return fig


def plot_drawdown(drawdown_series: pd.Series) -> go.Figure:
    """
    Create drawdown chart.

    Args:
        drawdown_series: Drawdown values as percentages (negative)

    Returns:
        Plotly figure
    """
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=drawdown_series.index,
            y=drawdown_series.values,
            fill="tozeroy",
            name="Drawdown",
            line=dict(color="#E94F37", width=1),
            fillcolor="rgba(233, 79, 55, 0.3)",
            hovertemplate="%{x|%Y-%m-%d}<br>Drawdown: %{y:.1f}%<extra></extra>",
        )
    )

    fig.update_layout(
        title="Portfolio Drawdown",
        xaxis_title="Date",
        yaxis_title="Drawdown (%)",
        hovermode="x unified",
        margin=dict(l=20, r=20, t=40, b=20),
        height=300,
    )

    return fig


def plot_correlation_heatmap(prices: pd.DataFrame) -> go.Figure:
    """
    Create correlation heatmap of holdings.

    Args:
        prices: DataFrame of asset prices

    Returns:
        Plotly figure
    """
    if prices.empty or len(prices.columns) < 2:
        # Return empty figure with message
        fig = go.Figure()
        fig.add_annotation(
            text="Need at least 2 holdings for correlation matrix",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        fig.update_layout(
            title="Correlation Heatmap",
            margin=dict(l=20, r=20, t=40, b=20),
            height=350,
        )
        return fig

    # Calculate correlation matrix from returns
    returns = prices.pct_change().dropna()
    corr_matrix = returns.corr()

    # Create heatmap
    fig = go.Figure(
        data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.index,
            colorscale="RdBu_r",
            zmid=0,
            zmin=-1,
            zmax=1,
            text=np.round(corr_matrix.values, 2),
            texttemplate="%{text}",
            textfont={"size": 12},
            hovertemplate="%{x} vs %{y}<br>Correlation: %{z:.2f}<extra></extra>",
        )
    )

    fig.update_layout(
        title="Holdings Correlation Matrix",
        margin=dict(l=20, r=20, t=40, b=20),
        height=max(300, 50 * len(corr_matrix.columns)),
    )

    return fig
