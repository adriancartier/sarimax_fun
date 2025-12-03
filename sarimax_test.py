"""
Generic SARIMAX Time Series Analysis Tool

This module provides functionality for fitting SARIMAX models to time series data
and generating analysis reports and visualizations. It uses synthetic daily time series
data for demonstration purposes.
"""

from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.table import Table
import statsmodels.api as sm
import itertools
import textwrap
from scipy.interpolate import make_interp_spline
import warnings
import json
import pickle
import os
from pathlib import Path
warnings.filterwarnings('ignore')


def generate_synthetic_daily_data(
    n_days=365,
    n_series=1,
    start_date=None,
    seed=42
):
    """
    Generate synthetic daily time series data with economic characteristics.
    
    Creates realistic economic time series with:
    - Business cycles (recessions/expansions)
    - Economic growth trends
    - Seasonal patterns
    - Realistic volatility
    
    Parameters:
    -----------
    n_days : int
        Number of days of data to generate
    n_series : int
        Number of different time series to generate (default: 1)
    start_date : str or datetime, optional
        Start date for the time series. If None, uses n_days days ago from today.
    seed : int
        Random seed for reproducibility
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with columns: 'series_id', 'date', 'target', 'exog_var_1', 'exog_var_2', 'volume'
        - target: Daily revenue/sales (economic output)
        - exog_var_1: Economic activity index (GDP-like indicator)
        - exog_var_2: Consumer confidence index
        - volume: Transaction volume
    """
    np.random.seed(seed)
    
    if start_date is None:
        start_date = datetime.now() - timedelta(days=n_days)
    elif isinstance(start_date, str):
        start_date = pd.to_datetime(start_date)
    
    dates = pd.date_range(start=start_date, periods=n_days, freq='D')
    
    all_data = []
    
    for series_idx in range(n_series):
        series_id = f"series_{series_idx + 1}"
        
        t = np.arange(len(dates))
        
        # Business cycle component (long-term economic cycles ~4-5 years)
        business_cycle_period = n_days / 4.5  # ~4.5 year cycle
        business_cycle = 0.3 * np.sin(2 * np.pi * t / business_cycle_period)
        
        # Economic growth trend (moderate positive growth)
        growth_trend = 0.08 * t / n_days  # 8% annualized growth
        
        # Exogenous variable 1: Economic Activity Index (GDP-like)
        # Combines trend, business cycle, weekly patterns, and noise
        weekly_pattern = 2 * np.sin(2 * np.pi * t / 7)  # Weekly seasonality
        monthly_pattern = 1.5 * np.sin(2 * np.pi * t / 30.44)  # Monthly seasonality
        exog_1 = (100 + growth_trend * 20 + business_cycle * 15 + 
                  weekly_pattern + monthly_pattern + 
                  np.random.normal(0, 3, len(dates)))
        exog_1 = np.maximum(exog_1, 50)  # Ensure positive values
        
        # Exogenous variable 2: Consumer Confidence Index
        # More volatile, responds to business cycle
        confidence_trend = 0.05 * t / n_days
        confidence_cycle = 0.4 * np.sin(2 * np.pi * t / business_cycle_period + np.pi/4)
        seasonal_confidence = 1.5 * np.sin(2 * np.pi * t / 365.25)  # Annual seasonality
        exog_2 = (50 + confidence_trend * 10 + confidence_cycle * 8 + 
                  seasonal_confidence + np.random.normal(0, 4, len(dates)))
        exog_2 = np.clip(exog_2, 20, 100)  # Keep in realistic range
        
        # Target variable: Daily Revenue (depends on economic conditions)
        # Has autoregressive structure (momentum in revenue)
        target = np.zeros(len(dates))
        base_level = 1000
        target[0] = base_level + np.random.normal(0, 50)
        
        for i in range(1, len(dates)):
            # AR(1) component (revenue persistence)
            ar_component = 0.65 * (target[i-1] - base_level)
            
            # Economic effects
            # Revenue increases with economic activity and consumer confidence
            economic_effect = 8 * (exog_1[i] - 100) / 100  # Scale by deviation from baseline
            confidence_effect = 5 * (exog_2[i] - 50) / 50  # Scale by deviation from baseline
            
            # Weekly seasonality (weekend effects)
            day_of_week = dates[i].dayofweek
            weekly_effect = -15 if day_of_week >= 5 else 0  # Lower on weekends
            
            # Monthly seasonality (end of month effects)
            day_of_month = dates[i].day
            monthly_effect = 10 if day_of_month > 25 else 0  # Higher at month end
            
            # Random economic shocks
            shock = np.random.normal(0, 30)
            # Occasional larger shocks (economic events)
            if np.random.random() < 0.02:  # 2% chance of large shock
                shock += np.random.choice([-100, 100]) * np.random.exponential(0.5)
            
            target[i] = (base_level + ar_component + economic_effect + 
                        confidence_effect + weekly_effect + monthly_effect + shock)
            target[i] = np.maximum(target[i], 100)  # Ensure positive revenue
        
        # Volume: Transaction volume (correlated with revenue but with different pattern)
        volume_base = 500
        volume = volume_base + 0.3 * (target - base_level) + np.random.normal(0, 20, len(dates))
        volume = np.maximum(volume, 50).astype(int)
        
        series_data = pd.DataFrame({
            'series_id': series_id,
            'date': dates,
            'target': target,
            'exog_var_1': exog_1,
            'exog_var_2': exog_2,
            'volume': volume
        })
        
        all_data.append(series_data)
    
    df = pd.concat(all_data, ignore_index=True)
    return df


def generate_synthetic_monthly_data(
    n_months=60,
    n_series=1,
    start_date=None,
    seed=42
):
    """
    Generate synthetic monthly time series data with economic characteristics.
    
    Creates realistic monthly economic time series with:
    - Business cycles (recessions/expansions)
    - Economic growth trends
    - Seasonal patterns
    - Realistic economic relationships
    
    Parameters:
    -----------
    n_months : int
        Number of months of data to generate
    n_series : int
        Number of different time series to generate (default: 1)
    start_date : str or datetime, optional
        Start date for the time series. If None, uses n_months months ago from today.
    seed : int
        Random seed for reproducibility
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with columns: 'series_id', 'date', 'target', 'exog_var_1', 'exog_var_2', 'volume'
        - target: Monthly GDP growth rate or economic output
        - exog_var_1: Inflation rate (CPI-like)
        - exog_var_2: Unemployment rate
        - volume: Economic activity index
    """
    np.random.seed(seed)
    
    if start_date is None:
        start_date = datetime.now() - pd.DateOffset(months=n_months)
    elif isinstance(start_date, str):
        start_date = pd.to_datetime(start_date)
    
    dates = pd.date_range(start=start_date, periods=n_months, freq='MS')  # MS = Month Start
    
    all_data = []
    
    for series_idx in range(n_series):
        series_id = f"series_{series_idx + 1}"
        
        t = np.arange(len(dates))
        
        # Business cycle component (typical 4-7 year economic cycle)
        cycle_period = n_months / 5.5  # ~5.5 year cycle
        business_cycle = 0.4 * np.sin(2 * np.pi * t / cycle_period)
        
        # Economic growth trend (moderate positive growth)
        growth_trend = 0.15 * t / n_months  # 1.5% annualized growth over period
        
        # Exogenous variable 1: Inflation Rate (CPI-like, typically 2-4% annually)
        # Inflation has some persistence and responds to business cycle
        inflation_base = 2.5  # Base inflation rate (%)
        inflation_cycle = 0.5 * np.sin(2 * np.pi * t / cycle_period + np.pi/3)
        inflation_trend = 0.01 * t / n_months  # Slight upward trend
        quarterly_pattern = 0.2 * np.sin(2 * np.pi * t / 3)  # Quarterly variation
        exog_1 = (inflation_base + inflation_trend + inflation_cycle + 
                  quarterly_pattern + np.random.normal(0, 0.3, len(dates)))
        exog_1 = np.clip(exog_1, 0.5, 8.0)  # Keep in realistic inflation range
        
        # Exogenous variable 2: Unemployment Rate
        # Counter-cyclical (high during recessions, low during expansions)
        unemployment_base = 5.0  # Base unemployment rate (%)
        unemployment_cycle = -1.5 * np.sin(2 * np.pi * t / cycle_period)  # Counter-cyclical
        unemployment_trend = -0.02 * t / n_months  # Slight downward trend
        seasonal_unemployment = 0.3 * np.sin(2 * np.pi * t / 12 + np.pi)  # Higher in winter
        exog_2 = (unemployment_base + unemployment_trend + unemployment_cycle + 
                  seasonal_unemployment + np.random.normal(0, 0.4, len(dates)))
        exog_2 = np.clip(exog_2, 3.0, 12.0)  # Keep in realistic unemployment range
        
        # Target variable: GDP Growth Rate (monthly, annualized)
        # Depends on inflation, unemployment, and has autoregressive structure
        target = np.zeros(len(dates))
        base_growth = 2.5  # Base GDP growth rate (%)
        target[0] = base_growth + np.random.normal(0, 0.5)
        
        for i in range(1, len(dates)):
            # AR(1) component (growth momentum)
            ar_component = 0.4 * (target[i-1] - base_growth)
            
            # Economic relationships
            # GDP growth negatively related to unemployment (Okun's law)
            unemployment_effect = -0.3 * (exog_2[i] - unemployment_base)
            
            # GDP growth negatively related to high inflation (economic overheating)
            inflation_effect = -0.2 * max(0, exog_1[i] - 3.0)  # Penalty for high inflation
            
            # Business cycle effect
            cycle_effect = business_cycle[i] * 2
            
            # Quarterly seasonality (Q4 typically stronger)
            quarter = (dates[i].month - 1) // 3
            quarterly_effect = 0.3 if quarter == 3 else 0  # Q4 boost
            
            # Random economic shocks
            shock = np.random.normal(0, 0.6)
            # Occasional larger shocks (recessions or booms)
            if np.random.random() < 0.03:  # 3% chance of large shock
                shock += np.random.choice([-2.0, 2.0]) * np.random.exponential(0.5)
            
            target[i] = (base_growth + ar_component + unemployment_effect + 
                        inflation_effect + cycle_effect + quarterly_effect + shock)
            target[i] = np.clip(target[i], -5.0, 8.0)  # Keep in realistic GDP growth range
        
        # Volume: Economic Activity Index (correlated with GDP growth)
        volume_base = 100
        volume = (volume_base + 5 * (target - base_growth) + 
                 np.random.normal(0, 3, len(dates)))
        volume = np.maximum(volume, 50).astype(int)
        
        series_data = pd.DataFrame({
            'series_id': series_id,
            'date': dates,
            'target': target,
            'exog_var_1': exog_1,
            'exog_var_2': exog_2,
            'volume': volume
        })
        
        all_data.append(series_data)
    
    df = pd.concat(all_data, ignore_index=True)
    return df


def calculate_monthly_report(data, series_id, model, start_date, end_date, target_col='target', exog_col='exog_var_1', volume_col='volume'):
    """
    Calculate monthly report comparing changes in exogenous variable and target variable.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Time series data
    series_id : str
        Identifier for the time series
    model : statsmodels model
        Fitted SARIMAX model
    start_date : datetime
        Start date for analysis
    end_date : datetime
        End date for analysis
    target_col : str
        Name of target variable column
    exog_col : str
        Name of exogenous variable column
    volume_col : str
        Name of volume/count column
    
    Returns:
    --------
    tuple
        (reports, report_rows, monthly_data, correlation_colors)
    """
    series_data = data[data['series_id'] == series_id].copy()
    series_data.set_index('date', inplace=True)
    
    date_filtered_data = series_data[(series_data.index >= start_date) & (series_data.index <= end_date)]
    
    monthly_data = date_filtered_data.resample('M').agg({
        volume_col: 'sum',
        target_col: 'mean',
        exog_col: 'mean'
    })
    
    reports = []
    report_rows = []
    correlation_colors = []
    
    for i in range(1, len(monthly_data)):
        start_value = monthly_data[exog_col].iloc[i-1]
        end_value = monthly_data[exog_col].iloc[i]
        change = (end_value - start_value)
        change_pct = (change / start_value) * 100 if start_value != 0 else 0
        
        change_str = f"{change_pct:+.2f}%\n({start_value:.2f} $\\rightarrow$ {end_value:.2f})"
        
        total_volume = int(monthly_data[volume_col].iloc[i])
        
        start_target = monthly_data[target_col].iloc[i-1]
        end_target = monthly_data[target_col].iloc[i]
        target_change = end_target - start_target
        total_target_change = target_change * total_volume
        
        # Get model coefficient for exogenous variable
        if exog_col in model.params.index:
            effect_per_unit = model.params[exog_col]
            model_predicted_change = effect_per_unit * change
            model_predicted_total = model_predicted_change * total_volume
        else:
            effect_per_unit = 0
            model_predicted_change = 0
            model_predicted_total = 0
        
        change_direction = '$\\uparrow$' if change > 0 else '$\\downarrow$'
        target_direction = '$\\uparrow$' if target_change > 0 else '$\\downarrow$'
        correlation_color = '#90EE90' if change_direction == target_direction else '#FFCCCB'
        correlation_arrows = f"{change_direction} {target_direction}"
        
        correlation_colors.append(correlation_color)
        
        report = (f"For the month starting {monthly_data.index[i-1].strftime('%Y-%m-%d')} we saw a {change_pct:.2f}% "
                  f"change in {exog_col} from {start_value:.2f} to {end_value:.2f}. "
                  f"Based on the fitted model, each unit change in {exog_col} "
                  f"yields a change of {effect_per_unit:.2f} units in {target_col}. "
                  f"The model estimates a total change in {target_col} for the month, "
                  f"considering the volume ({total_volume}), is {model_predicted_total:,.2f}. "
                  f"When comparing against the raw data, the total change in {target_col} is {total_target_change:,.2f}.")
        
        reports.append(report)
        report_rows.append({
            'Month of': monthly_data.index[i-1].strftime('%Y-%m'),
            f'{exog_col} Change (%)': change_str,
            f'{target_col} Change': target_change,
            f'Total {target_col} Change': total_target_change,
            'Volume': total_volume,
            'Correlation': correlation_arrows,
            f'{target_col} Change (%)': f"{(target_change / start_target) * 100:.2f}%" if start_target != 0 else "N/A"
        })
    
    return reports, report_rows, monthly_data, correlation_colors


def plot_monthly_comparison(monthly_data, series_id, report_rows, correlation_colors, date_range, 
                           exog_col='exog_var_1', target_col='target'):
    """
    Plot monthly comparison of exogenous variable changes and target variable changes.
    
    Parameters:
    -----------
    monthly_data : pd.DataFrame
        Monthly aggregated data
    series_id : str
        Identifier for the time series
    report_rows : list of dict
        Report data rows
    correlation_colors : list of str
        Colors for correlation indicators
    date_range : str
        Date range string for title
    exog_col : str
        Name of exogenous variable column
    target_col : str
        Name of target variable column
    
    Returns:
    --------
    str
        Filename of saved plot
    """
    fig, ax1 = plt.subplots(figsize=(20, 14), facecolor='white')

    plot_dates = [pd.to_datetime(row['Month of']) for row in report_rows]
    exog_changes = [float(row[f'{exog_col} Change (%)'].split('\n')[0].replace('%', '')) for row in report_rows]
    target_changes = [row[f'{target_col} Change'] for row in report_rows]

    plt.subplots_adjust(bottom=0.4)

    ax1.plot(plot_dates, exog_changes, 
             color='#0D6EFD', marker='o', label=f'{exog_col} Change')
    
    for x, y, txt in zip(plot_dates, exog_changes, exog_changes):
        ax1.annotate(f'{txt:.2f}', (x, y), 
                     textcoords="offset points", xytext=(0,15), 
                     ha='center', fontsize=10)
    
    ax2 = ax1.twinx()
    ax2.plot(plot_dates, target_changes, 
             color='#6B7280', marker='o', label=f'{target_col} Change')
    
    for x, y, txt in zip(plot_dates, target_changes, target_changes):
        ax2.annotate(f'{txt:.2f}', (x, y), 
                     textcoords="offset points", xytext=(0,15), 
                     ha='center', fontsize=10)

    ax1.set_xlabel('Date', color='#374151', weight='bold', fontsize=14)
    ax1.set_ylabel(f'{exog_col} Change (%)', color='#084298', weight='bold', fontsize=14)
    ax2.set_ylabel(f'{target_col} Change', color='#374151', weight='bold', fontsize=14)

    for ax in [ax1, ax2]:
        ax.tick_params(axis='both', labelcolor='#374151', labelsize=10)

    plt.setp(ax1.get_xticklabels(), rotation=45, ha='right')

    plt.title(
        f'Monthly Report: {exog_col} vs {target_col} for {series_id} ({date_range})',
        color='#374151',
        weight='bold',
        fontsize=16,
        pad=20
    )

    table_data = [
        ['Month of'] + [row['Month of'] for row in report_rows],
        [f'{exog_col} Change (%)'] + [row[f'{exog_col} Change (%)'] for row in report_rows],
        ['Correlation'] + [row['Correlation'] for row in report_rows],
        [f'{target_col} Change'] + [f"{row[f'{target_col} Change']:,.2f}" for row in report_rows],
        [f'Total {target_col} Change'] + [f"{row[f'Total {target_col} Change']:,.2f}" for row in report_rows],
        ['Volume'] + [f"{row['Volume']:,}" for row in report_rows]
    ]

    table = Table(ax1, bbox=[0, -0.8, 1, 0.35])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(2.2, 2.2)

    col_widths = [0.8] + [0.4] * len(report_rows)
    row_heights = [0.15] * 6

    new_correlation_colors = []
    for row in report_rows:
        arrows = row['Correlation']
        if ('$\\uparrow$ $\\uparrow$' in arrows) or ('$\\downarrow$ $\\downarrow$' in arrows):
            new_correlation_colors.append('#90EE90')
        else:
            new_correlation_colors.append('#FFCCCB')

    for i, row in enumerate(table_data):
        for j, cell in enumerate(row):
            cell_obj = table.add_cell(i, j, 
                                    width=col_widths[j],
                                    height=row_heights[i],
                                    text=cell,
                                    loc='center')
            
            if j == 0:
                cell_obj._text.set_wrap(True)
                cell_obj.set_edgecolor('white')
                cell_obj.PAD = 0.4
            else:
                cell_obj.PAD = 0.3
            
            if i == 0:
                cell_obj.set_facecolor('#0D6EFD')
                cell_obj.set_text_props(color='white')
            elif i == 1:
                cell_obj.set_text_props(color='#0D6EFD')
            elif i == 2 and j > 0:
                if '$\\uparrow$' in cell or '$\\downarrow$' in cell:
                    cell_obj.set_facecolor(new_correlation_colors[j-1])
            elif i in [3, 4]:
                cell_obj.set_text_props(color='#6B7280')
                
            cell_obj.set_edgecolor('lightgrey')

    ax1.add_table(table)

    fig.legend(
        loc='upper center', 
        bbox_to_anchor=(0.5, -0.15), 
        ncol=2,
        fontsize='small'
    )

    # Create plots directory if it doesn't exist
    plots_dir = Path('plots')
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d")
    filename = plots_dir / f"{series_id}_Monthly_Comparison_{timestamp}.png"
    plt.savefig(filename, bbox_inches='tight')
    print(f"Saved monthly comparison plot to: {filename}")
    plt.show()

    return str(filename)


def detect_seasonality(endog, max_lag=None, min_period=2, max_period=None):
    """
    Automatically detect seasonal period from time series data using ACF analysis.
    
    Parameters:
    -----------
    endog : pd.Series or array-like
        Time series data
    max_lag : int, optional
        Maximum lag to check for seasonality. If None, uses min(len(endog)//2, 50)
    min_period : int
        Minimum seasonal period to consider (default: 2)
    max_period : int, optional
        Maximum seasonal period to consider. If None, uses max_lag//2
    
    Returns:
    --------
    int
        Detected seasonal period, or 1 if no clear seasonality found
    """
    if len(endog) < 20:
        return 1  # Not enough data to detect seasonality
    
    if max_lag is None:
        max_lag = min(len(endog) // 2, 50)
    
    if max_period is None:
        max_period = max_lag // 2
    
    # Calculate ACF
    try:
        acf_values, confint = sm.tsa.acf(endog, nlags=max_lag, alpha=0.05, fft=True)
    except:
        # Fallback if ACF calculation fails
        return 1
    
    # Common seasonal periods to check (in order of likelihood)
    common_periods = [7, 12, 52, 4, 30, 365, 24, 168]  # weekly, monthly, yearly, quarterly, etc.
    
    # Filter to periods that are within our range
    candidate_periods = [p for p in common_periods if min_period <= p <= max_period]
    
    # Score each candidate period based on ACF peaks
    period_scores = {}
    
    for period in candidate_periods:
        if period >= len(acf_values):
            continue
        
        # Check ACF values at the period and its multiples
        score = 0
        peaks_found = 0
        
        # Check the period itself and first few multiples
        for multiple in [1, 2, 3]:
            lag = period * multiple
            if lag < len(acf_values):
                acf_val = abs(acf_values[lag])
                # Higher ACF at seasonal lags indicates stronger seasonality
                if acf_val > 0.1:  # Threshold for significance
                    score += acf_val * (1.0 / multiple)  # Weight by inverse of multiple
                    peaks_found += 1
        
        # Also check nearby lags (period ± 1) to account for slight variations
        for offset in [-1, 0, 1]:
            lag = period + offset
            if 0 < lag < len(acf_values):
                acf_val = abs(acf_values[lag])
                if acf_val > 0.1:
                    score += acf_val * 0.5  # Lower weight for nearby lags
        
        if peaks_found > 0:
            period_scores[period] = score / (peaks_found + 1)  # Normalize by number of peaks
    
    # If we found strong candidates, return the best one
    if period_scores:
        best_period = max(period_scores, key=period_scores.get)
        best_score = period_scores[best_period]
        
        # Only return if score is above threshold
        if best_score > 0.15:
            return best_period
    
    # If no clear seasonality found, try to infer from data frequency
    if hasattr(endog, 'index') and isinstance(endog.index, pd.DatetimeIndex):
        freq = pd.infer_freq(endog.index)
        if freq:
            # Map common frequencies to seasonal periods
            freq_map = {
                'D': 7,      # Daily -> weekly
                'W': 52,     # Weekly -> yearly
                'M': 12,     # Monthly -> yearly
                'Q': 4,      # Quarterly -> yearly
                'A': 1,      # Annual -> no seasonality
            }
            # Check for frequency patterns
            for pattern, period in freq_map.items():
                if pattern in freq:
                    return period if period <= max_period else 1
    
    # Default: no seasonality
    return 1


def fit_sarimax_model(data, series_id, target_col='target', exog_vars=None, seasonal_period='auto'):
    """
    Fit SARIMAX model to time series data with automatic seasonality detection.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Time series data
    series_id : str
        Identifier for the time series
    target_col : str
        Name of target variable column
    exog_vars : list of str
        List of exogenous variable column names
    seasonal_period : int or 'auto' or None
        Seasonal period for SARIMAX model. 
        - 'auto' (default): Automatically detects seasonality from the data using ACF analysis
        - int: Use specified seasonal period (e.g., 7 for weekly, 12 for monthly)
        - None or 1: No seasonality
    
    Returns:
    --------
    statsmodels model
        Fitted SARIMAX model
    """
    if exog_vars is None:
        exog_vars = ['exog_var_1']
    
    series_data = data[data['series_id'] == series_id].copy()
    series_data.set_index('date', inplace=True)
    series_data = series_data.sort_index()
    
    endog = series_data[target_col]
    exog = series_data[exog_vars]
    
    # Handle missing values
    exog = exog.fillna(method='ffill').fillna(method='bfill')
    endog = endog.fillna(method='ffill').fillna(method='bfill')
    
    # Auto-detect seasonality if requested
    if seasonal_period == 'auto':
        detected_period = detect_seasonality(endog)
        if detected_period > 1:
            print(f"  Auto-detected seasonal period: {detected_period}")
            seasonal_period = detected_period
        else:
            print(f"  No significant seasonality detected, using non-seasonal model")
            seasonal_period = 1
    elif seasonal_period is None:
        seasonal_period = 1  # Explicitly no seasonality
    
    # Grid search for best parameters
    p = d = q = range(0, 2)
    P = D = Q = range(0, 2)
    s = [seasonal_period] if seasonal_period and seasonal_period > 1 else [1]
    
    pdq = list(itertools.product(p, d, q))
    seasonal_pdq = list(itertools.product(P, D, Q, s))
    
    best_aic = float("inf")
    best_model = None
    best_order = None
    best_seasonal_order = None
    
    for param in pdq:
        for param_seasonal in seasonal_pdq:
            try:
                model = sm.tsa.statespace.SARIMAX(
                    endog, 
                    exog=exog, 
                    order=param, 
                    seasonal_order=param_seasonal
                )
                results = model.fit(disp=False, maxiter=50)
                if results.aic < best_aic:
                    best_aic = results.aic
                    best_model = results
                    best_order = param
                    best_seasonal_order = param_seasonal
            except:
                continue
    
    if best_model is None:
        # Fallback to simple model if grid search fails
        best_order = (1, 1, 1)
        best_seasonal_order = (1, 1, 1, 7)
        model = sm.tsa.statespace.SARIMAX(endog, exog=exog, order=best_order, seasonal_order=best_seasonal_order)
        best_model = model.fit(disp=False)
    
    # Store optimal parameters in model object for later retrieval
    best_model.optimal_order = best_order
    best_model.optimal_seasonal_order = best_seasonal_order
    best_model.optimal_aic = best_aic
    
    return best_model


def extract_model_results(model, series_id, exog_vars, target_col='target', 
                         series_data=None, report_rows=None):
    """
    Extract comprehensive model results into a structured dictionary for LLM interpretation.
    
    Parameters:
    -----------
    model : statsmodels model
        Fitted SARIMAX model results
    series_id : str
        Identifier for the time series
    exog_vars : list of str
        List of exogenous variable names
    target_col : str
        Name of target variable
    series_data : pd.DataFrame, optional
        Original time series data for summary statistics
    report_rows : list of dict, optional
        Monthly report rows for inclusion in results
    
    Returns:
    --------
    dict
        Structured dictionary containing all model information
    """
    residuals = model.resid
    
    # Extract optimal parameters (from grid search)
    optimal_order = None
    optimal_seasonal_order = None
    optimal_aic = None
    if hasattr(model, 'optimal_order'):
        optimal_order = list(model.optimal_order) if model.optimal_order else None
    if hasattr(model, 'optimal_seasonal_order'):
        optimal_seasonal_order = list(model.optimal_seasonal_order) if model.optimal_seasonal_order else None
    if hasattr(model, 'optimal_aic'):
        optimal_aic = float(model.optimal_aic)
    
    # Extract model parameters
    model_info = {
        'series_id': series_id,
        'target_variable': target_col,
        'exogenous_variables': exog_vars,
        'model_type': 'SARIMAX',
        'model_order': str(model.model_orders),
        'seasonal_order': str(model.seasonal_orders) if hasattr(model, 'seasonal_orders') else None,
        'optimal_parameters': {
            'arima_order': optimal_order,  # (p, d, q)
            'seasonal_order': optimal_seasonal_order,  # (P, D, Q, s)
            'aic_at_optimal': optimal_aic,
            'parameter_notation': {
                'arima': {
                    'p': optimal_order[0] if optimal_order and len(optimal_order) > 0 else None,
                    'd': optimal_order[1] if optimal_order and len(optimal_order) > 1 else None,
                    'q': optimal_order[2] if optimal_order and len(optimal_order) > 2 else None,
                },
                'seasonal': {
                    'P': optimal_seasonal_order[0] if optimal_seasonal_order and len(optimal_seasonal_order) > 0 else None,
                    'D': optimal_seasonal_order[1] if optimal_seasonal_order and len(optimal_seasonal_order) > 1 else None,
                    'Q': optimal_seasonal_order[2] if optimal_seasonal_order and len(optimal_seasonal_order) > 2 else None,
                    's': optimal_seasonal_order[3] if optimal_seasonal_order and len(optimal_seasonal_order) > 3 else None,
                }
            }
        },
        'timestamp': datetime.now().isoformat(),
    }
    
    # Model fit statistics
    fit_stats = {
        'aic': float(model.aic) if hasattr(model, 'aic') else None,
        'bic': float(model.bic) if hasattr(model, 'bic') else None,
        'log_likelihood': float(model.llf) if hasattr(model, 'llf') else None,
        'n_observations': int(model.nobs) if hasattr(model, 'nobs') else None,
        'n_parameters': int(model.df_model) if hasattr(model, 'df_model') else None,
    }
    
    # Coefficients and significance
    coefficients = {}
    for param_name in model.params.index:
        param_value = float(model.params[param_name])
        p_value = float(model.pvalues[param_name]) if param_name in model.pvalues.index else None
        is_significant = p_value < 0.05 if p_value is not None else None
        
        coefficients[param_name] = {
            'value': param_value,
            'p_value': p_value,
            'is_significant': is_significant,
            'interpretation': _interpret_parameter(param_name, param_value, p_value, exog_vars, target_col)
        }
    
    # Residual statistics
    residual_stats = {
        'mean': float(np.mean(residuals)),
        'std': float(np.std(residuals)),
        'min': float(np.min(residuals)),
        'max': float(np.max(residuals)),
        'q25': float(np.percentile(residuals, 25)),
        'median': float(np.median(residuals)),
        'q75': float(np.percentile(residuals, 75)),
        'skewness': float(pd.Series(residuals).skew()),
        'kurtosis': float(pd.Series(residuals).kurtosis()),
    }
    
    # Data summary statistics
    data_summary = {}
    if series_data is not None and target_col in series_data.columns:
        data_summary = {
            'target_variable': {
                'mean': float(series_data[target_col].mean()),
                'std': float(series_data[target_col].std()),
                'min': float(series_data[target_col].min()),
                'max': float(series_data[target_col].max()),
                'n_observations': int(len(series_data)),
                'date_range': {
                    'start': str(series_data.index.min()) if hasattr(series_data.index, 'min') else None,
                    'end': str(series_data.index.max()) if hasattr(series_data.index, 'max') else None,
                }
            }
        }
        
        for exog_var in exog_vars:
            if exog_var in series_data.columns:
                data_summary[exog_var] = {
                    'mean': float(series_data[exog_var].mean()),
                    'std': float(series_data[exog_var].std()),
                    'min': float(series_data[exog_var].min()),
                    'max': float(series_data[exog_var].max()),
                }
    
    # Model summary text
    model_summary_text = str(model.summary()) if hasattr(model, 'summary') else None
    
    # Compile results
    results = {
        'model_info': model_info,
        'fit_statistics': fit_stats,
        'coefficients': coefficients,
        'residual_statistics': residual_stats,
        'data_summary': data_summary,
        'model_summary_text': model_summary_text,
        'monthly_reports': report_rows if report_rows else None,
    }
    
    return results


def _interpret_parameter(param_name, value, p_value, exog_vars, target_col):
    """Helper function to generate interpretation text for a parameter."""
    if param_name in exog_vars:
        significance = "statistically significant" if p_value and p_value < 0.05 else "not statistically significant"
        return f"For every 1 unit increase in {param_name}, {target_col} changes by {value:.4f} units ({significance}, p={p_value:.4f})"
    elif 'ar.' in param_name.lower():
        return f"Autoregressive parameter: {param_name} = {value:.4f} indicates the influence of past values"
    elif 'ma.' in param_name.lower():
        return f"Moving average parameter: {param_name} = {value:.4f} indicates the influence of past forecast errors"
    elif 'sigma' in param_name.lower():
        return f"Error variance parameter: {param_name} = {value:.4f}"
    else:
        return f"Parameter {param_name} = {value:.4f}"


def save_model_results(model, series_id, exog_vars, target_col='target', 
                      output_dir='model_results', series_data=None, report_rows=None,
                      save_pickle=True, save_json=True, save_summary=True, save_parameters=True):
    """
    Save SARIMAX model results in multiple formats suitable for LLM interpretation.
    
    Parameters:
    -----------
    model : statsmodels model
        Fitted SARIMAX model results
    series_id : str
        Identifier for the time series
    exog_vars : list of str
        List of exogenous variable names
    target_col : str
        Name of target variable
    output_dir : str
        Directory to save results (will be created if it doesn't exist)
    series_data : pd.DataFrame, optional
        Original time series data for summary statistics
    report_rows : list of dict, optional
        Monthly report rows for inclusion in results
    save_pickle : bool
        Whether to save the model object as pickle file
    save_json : bool
        Whether to save structured results as JSON
    save_summary : bool
        Whether to save human-readable text summary
    save_parameters : bool
        Whether to save optimal parameters to a separate JSON file
    
    Returns:
    --------
    dict
        Dictionary with paths to saved files
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_filename = f"{series_id}_{timestamp}"
    
    saved_files = {}
    
    # Extract model results
    model_results = extract_model_results(model, series_id, exog_vars, target_col, 
                                         series_data, report_rows)
    
    # Save as JSON (for LLM consumption)
    if save_json:
        json_path = output_path / f"{base_filename}_results.json"
        # Convert numpy types to native Python types for JSON serialization
        json_results = _convert_to_json_serializable(model_results)
        with open(json_path, 'w') as f:
            json.dump(json_results, f, indent=2, default=str)
        saved_files['json'] = str(json_path)
        print(f"Saved JSON results to: {json_path}")
    
    # Save model object as pickle (for later reloading)
    if save_pickle:
        pickle_path = output_path / f"{base_filename}_model.pkl"
        with open(pickle_path, 'wb') as pickle_file:
            pickle.dump(model, pickle_file)
        saved_files['pickle'] = str(pickle_path)
        print(f"Saved model pickle to: {pickle_path}")
    
    # Save human-readable summary
    if save_summary:
        summary_path = output_path / f"{base_filename}_summary.txt"
        summary_text = _generate_summary_text(model_results, model)
        with open(summary_path, 'w') as f:
            f.write(summary_text)
        saved_files['summary'] = str(summary_path)
        print(f"Saved text summary to: {summary_path}")
    
    # Save optimal parameters to a separate file
    if save_parameters and 'optimal_parameters' in model_results['model_info']:
        params_path = output_path / f"{base_filename}_optimal_parameters.json"
        opt_params = model_results['model_info']['optimal_parameters']
        
        # Create a clean parameters file
        parameters_data = {
            'series_id': series_id,
            'target_variable': target_col,
            'exogenous_variables': exog_vars,
            'optimal_arima_order': {
                'p': opt_params['parameter_notation']['arima']['p'],
                'd': opt_params['parameter_notation']['arima']['d'],
                'q': opt_params['parameter_notation']['arima']['q'],
                'notation': f"SARIMA({opt_params['parameter_notation']['arima']['p']},{opt_params['parameter_notation']['arima']['d']},{opt_params['parameter_notation']['arima']['q']})"
            },
            'optimal_seasonal_order': {
                'P': opt_params['parameter_notation']['seasonal']['P'],
                'D': opt_params['parameter_notation']['seasonal']['D'],
                'Q': opt_params['parameter_notation']['seasonal']['Q'],
                's': opt_params['parameter_notation']['seasonal']['s'],
                'notation': f"({opt_params['parameter_notation']['seasonal']['P']},{opt_params['parameter_notation']['seasonal']['D']},{opt_params['parameter_notation']['seasonal']['Q']},{opt_params['parameter_notation']['seasonal']['s']})"
            },
            'full_notation': f"SARIMA{opt_params['arima_order']}{opt_params['seasonal_order']}",
            'aic_at_optimal': opt_params['aic_at_optimal'],
            'timestamp': model_results['model_info']['timestamp']
        }
        
        with open(params_path, 'w') as f:
            json.dump(parameters_data, f, indent=2, default=str)
        saved_files['parameters'] = str(params_path)
        print(f"Saved optimal parameters to: {params_path}")
    
    return saved_files


def _convert_to_json_serializable(obj):
    """Recursively convert numpy types to native Python types for JSON serialization."""
    if isinstance(obj, dict):
        return {key: _convert_to_json_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [_convert_to_json_serializable(item) for item in obj]
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif pd.isna(obj):
        return None
    else:
        return obj


def _generate_summary_text(model_results, model):
    """Generate a human-readable text summary of the model results."""
    lines = []
    lines.append("=" * 80)
    lines.append(f"SARIMAX Model Results Summary")
    lines.append("=" * 80)
    lines.append("")
    
    # Model info
    info = model_results['model_info']
    lines.append(f"Series ID: {info['series_id']}")
    lines.append(f"Target Variable: {info['target_variable']}")
    lines.append(f"Exogenous Variables: {', '.join(info['exogenous_variables'])}")
    lines.append(f"Model Order: {info['model_order']}")
    if info['seasonal_order']:
        lines.append(f"Seasonal Order: {info['seasonal_order']}")
    lines.append(f"Analysis Date: {info['timestamp']}")
    lines.append("")
    
    # Optimal parameters from grid search
    if 'optimal_parameters' in info and info['optimal_parameters']['arima_order']:
        lines.append("-" * 80)
        lines.append("Optimal Parameters (Selected by Grid Search)")
        lines.append("-" * 80)
        opt_params = info['optimal_parameters']
        if opt_params['arima_order']:
            p, d, q = opt_params['arima_order']
            lines.append(f"ARIMA Order (p, d, q): ({p}, {d}, {q})")
            lines.append(f"  - p (AR order): {p}")
            lines.append(f"  - d (differencing): {d}")
            lines.append(f"  - q (MA order): {q}")
        if opt_params['seasonal_order']:
            P, D, Q, s = opt_params['seasonal_order']
            lines.append(f"Seasonal Order (P, D, Q, s): ({P}, {D}, {Q}, {s})")
            lines.append(f"  - P (seasonal AR order): {P}")
            lines.append(f"  - D (seasonal differencing): {D}")
            lines.append(f"  - Q (seasonal MA order): {Q}")
            lines.append(f"  - s (seasonal period): {s}")
        if opt_params['aic_at_optimal']:
            lines.append(f"AIC at Optimal Parameters: {opt_params['aic_at_optimal']:.2f}")
        lines.append("")
    
    # Fit statistics
    lines.append("-" * 80)
    lines.append("Model Fit Statistics")
    lines.append("-" * 80)
    fit = model_results['fit_statistics']
    lines.append(f"AIC (Akaike Information Criterion): {fit['aic']:.2f}")
    lines.append(f"BIC (Bayesian Information Criterion): {fit['bic']:.2f}")
    lines.append(f"Log Likelihood: {fit['log_likelihood']:.2f}")
    lines.append(f"Number of Observations: {fit['n_observations']}")
    lines.append(f"Number of Parameters: {fit['n_parameters']}")
    lines.append("")
    
    # Coefficients
    lines.append("-" * 80)
    lines.append("Model Coefficients")
    lines.append("-" * 80)
    for param_name, param_info in model_results['coefficients'].items():
        lines.append(f"\n{param_name}:")
        lines.append(f"  Value: {param_info['value']:.6f}")
        lines.append(f"  P-value: {param_info['p_value']:.6f}")
        lines.append(f"  Significant: {'Yes' if param_info['is_significant'] else 'No'}")
        lines.append(f"  Interpretation: {param_info['interpretation']}")
    lines.append("")
    
    # Residual statistics
    lines.append("-" * 80)
    lines.append("Residual Statistics")
    lines.append("-" * 80)
    resid = model_results['residual_statistics']
    lines.append(f"Mean: {resid['mean']:.6f}")
    lines.append(f"Standard Deviation: {resid['std']:.6f}")
    lines.append(f"Min: {resid['min']:.6f}")
    lines.append(f"Max: {resid['max']:.6f}")
    lines.append(f"25th Percentile: {resid['q25']:.6f}")
    lines.append(f"Median: {resid['median']:.6f}")
    lines.append(f"75th Percentile: {resid['q75']:.6f}")
    lines.append(f"Skewness: {resid['skewness']:.6f}")
    lines.append(f"Kurtosis: {resid['kurtosis']:.6f}")
    lines.append("")
    
    # Data summary
    if model_results['data_summary']:
        lines.append("-" * 80)
        lines.append("Data Summary Statistics")
        lines.append("-" * 80)
        for var_name, var_stats in model_results['data_summary'].items():
            if isinstance(var_stats, dict):
                lines.append(f"\n{var_name}:")
                for stat_name, stat_value in var_stats.items():
                    if isinstance(stat_value, dict):
                        lines.append(f"  {stat_name}:")
                        for k, v in stat_value.items():
                            lines.append(f"    {k}: {v}")
                    else:
                        lines.append(f"  {stat_name}: {stat_value}")
        lines.append("")
    
    # Model summary
    if model_results['model_summary_text']:
        lines.append("-" * 80)
        lines.append("Full Model Summary")
        lines.append("-" * 80)
        lines.append(model_results['model_summary_text'])
        lines.append("")
    
    return "\n".join(lines)


def interpret_coefficients(results, exog_vars, target_col='target'):
    """
    Interpret model coefficients.
    
    Parameters:
    -----------
    results : statsmodels model
        Fitted model results
    exog_vars : list of str
        List of exogenous variable names
    target_col : str
        Name of target variable
    
    Returns:
    --------
    list of str
        List of interpretation strings
    """
    interpretations = []
    for coef in results.pvalues.index:
        pval = results.pvalues[coef]
        coef_value = results.params[coef]
        
        if coef in exog_vars:
            if pval < 0.05:
                interpretation = (f"{coef}: For every 1 unit increase, {target_col} changes by "
                                f"{coef_value:.2f} units. (p-value={pval:.3e})")
            else:
                interpretation = (f"{coef}: For every 1 unit increase, {target_col} changes by "
                                f"{coef_value:.2f} units. This result is not statistically significant. "
                                f"(p-value={pval:.3e})")
        elif coef == 'ma.L1':
            interpretation = (f"{coef}: {target_col} is influenced by the error in the previous period's "
                           f"forecast by {coef_value:.2f} units. (p-value={pval:.3e})")
        elif coef == 'ma.S.L7':
            interpretation = (f"{coef}: {target_col} is affected by the error in the forecast from one "
                           f"week ago by {coef_value:.3f} units. (p-value={pval:.3e})")
        else:
            interpretation = f"{coef}: The coefficient is {coef_value:.2f}, with a p-value of {pval:.3e}."
        
        interpretations.append("\n".join(textwrap.wrap(interpretation, width=150)))
    
    return interpretations


def plot_diagnostics(results, series_id):
    """
    Plot diagnostic plots for the fitted model.
    
    Parameters:
    -----------
    results : statsmodels model
        Fitted model results
    series_id : str
        Identifier for the time series
    """
    residuals = results.resid

    fig, ax = plt.subplots(2, 2, figsize=(15, 10), facecolor='white')
    ax[0, 0].plot(residuals, color='#6B7280')
    ax[0, 0].set_title('Residuals')
    ax[0, 0].set_xlabel('Date')
    ax[0, 0].set_ylabel('Residuals')
    ax[0, 0].grid(False)

    sm.graphics.tsa.plot_acf(residuals, lags=30, ax=ax[0, 1], color='#6B7280')
    ax[0, 1].set_title('ACF of Residuals')
    ax[0, 1].grid(False)
    
    sm.graphics.tsa.plot_pacf(residuals, lags=30, ax=ax[1, 0], color='#6B7280')
    ax[1, 0].set_title('PACF of Residuals')
    ax[1, 0].grid(False)

    sm.qqplot(residuals, line='s', ax=ax[1, 1], color='#6B7280')
    ax[1, 1].set_title('Q-Q Plot')
    ax[1, 1].grid(False)

    plt.suptitle(f'Model Diagnostics for {series_id}', fontsize=14, weight='bold')
    plt.tight_layout()
    
    # Create plots directory if it doesn't exist
    plots_dir = Path('plots')
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Save the plot
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = plots_dir / f"{series_id}_Diagnostics_{timestamp}.png"
    plt.savefig(filename, bbox_inches='tight', dpi=150)
    print(f"Saved diagnostics plot to: {filename}")
    plt.show()
    
    return str(filename)


def plot_model_fit(series_data, series_id, results, target_col='target'):
    """
    Plot actual vs fitted values.
    
    Parameters:
    -----------
    series_data : pd.DataFrame
        Time series data
    series_id : str
        Identifier for the time series
    results : statsmodels model
        Fitted model results
    target_col : str
        Name of target variable column
    """
    fig, ax = plt.subplots(figsize=(15, 8), facecolor='white')
    series_data['fitted'] = results.fittedvalues
    ax.plot(series_data.index, series_data[target_col], color='#6B7280', label=f'Actual {target_col}')
    ax.plot(series_data.index, series_data['fitted'], color='red', linestyle='--', label=f'Fitted {target_col}')
    ax.set_xlabel('Date')
    ax.set_ylabel(target_col)
    ax.set_title(f'Actual vs Fitted {target_col} for {series_id}')
    ax.legend()
    ax.grid(False)
    
    # Create plots directory if it doesn't exist
    plots_dir = Path('plots')
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Save the plot
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = plots_dir / f"{series_id}_ModelFit_{timestamp}.png"
    plt.savefig(filename, bbox_inches='tight', dpi=150)
    print(f"Saved model fit plot to: {filename}")
    plt.show()
    
    return str(filename)


def plot_time_series_with_exog(series_data, series_id, interpretations, 
                               target_col='target', exog_col='exog_var_1'):
    """
    Plot target variable and exogenous variable on dual y-axes.
    
    Parameters:
    -----------
    series_data : pd.DataFrame
        Time series data
    series_id : str
        Identifier for the time series
    interpretations : list of str
        Model interpretation strings
    target_col : str
        Name of target variable column
    exog_col : str
        Name of exogenous variable column
    
    Returns:
    --------
    str
        Filename of saved plot
    """
    fig, ax1 = plt.subplots(figsize=(15, 8), facecolor='white')

    data = series_data.copy()
    data[target_col] = data[target_col].fillna(method='ffill').fillna(method='bfill')
    data[exog_col] = data[exog_col].fillna(method='ffill').fillna(method='bfill')

    ax1.plot(data.index, data[target_col], color='#0D6EFD', marker='o', 
             markersize=3, label=target_col, alpha=0.7)
    
    ax2 = ax1.twinx()
    ax2.plot(data.index, data[exog_col], color='#6B7280', marker='s', 
             markersize=3, label=exog_col, alpha=0.7, linestyle='--')

    ax1.set_xlabel('Date', color='#374151', weight='bold', fontsize=14)
    ax1.set_ylabel(target_col, color='#084298', weight='bold', fontsize=14)
    ax2.set_ylabel(exog_col, color='#374151', weight='bold', fontsize=14)

    ax1.tick_params(axis='y', labelcolor='#084298')
    ax2.tick_params(axis='y', labelcolor='#374151')
    ax1.tick_params(axis='x', labelcolor='#374151')

    ax1.grid(False)
    ax2.grid(False)

    fig.tight_layout(pad=3)
    plt.title(
        f'Daily {target_col} and {exog_col} for {series_id}',
        color='#374151',
        weight='bold',
        fontsize=18
    )

    if interpretations:
        annotation_text = "\n".join(interpretations[:5])  # Limit to first 5 interpretations
        props = dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.5)
        ax1.text(
            -0.05, -0.2,
            annotation_text, 
            transform=ax1.transAxes, 
            fontsize=10, 
            verticalalignment='top', 
            bbox=props
        )

    fig.legend(
        loc='lower right', 
        bbox_to_anchor=(1.0, -0.2)
    )

    # Create plots directory if it doesn't exist
    plots_dir = Path('plots')
    plots_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d")
    filename = plots_dir / f"{series_id}_Daily_TimeSeries_{timestamp}.png"
    plt.savefig(filename, bbox_inches='tight')
    print(f"Saved time series plot to: {filename}")
    plt.show()

    return str(filename)


def analyze_series(df, series_id, days_lookback, exog_vars=None, target_col='target', 
                  exog_col='exog_var_1', volume_col='volume', save_plots=True, seasonal_period='auto',
                  save_model_results=False, model_output_dir='model_results'):
    """
    Analyze a single time series.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Time series data
    series_id : str
        Identifier for the time series
    days_lookback : int
        Number of days to look back for analysis. For monthly data, this still represents
        days but will be converted appropriately based on the data frequency.
    exog_vars : list of str
        List of exogenous variable column names
    target_col : str
        Name of target variable column
    exog_col : str
        Name of primary exogenous variable column for reporting
    volume_col : str
        Name of volume column
    save_plots : bool
        Whether to generate and save plots
    seasonal_period : int or 'auto' or None
        Seasonal period for SARIMAX model. 
        - 'auto' (default): Automatically detects seasonality from the data using ACF analysis
        - int: Use specified seasonal period (e.g., 7 for weekly, 12 for monthly)
        - None: No seasonality (non-seasonal model)
    save_model_results : bool
        Whether to save model results in JSON, pickle, and text formats for LLM interpretation
    model_output_dir : str
        Directory to save model results if save_model_results is True
    
    Returns:
    --------
    tuple
        (reports, report_rows, model, saved_files)
        saved_files is None if save_model_results is False, otherwise a dict with file paths
    """
    if exog_vars is None:
        exog_vars = [exog_col]
    
    series_data = df[df['series_id'] == series_id].copy()
    if len(series_data) < 20:
        return None, None, None
        
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days_lookback)
    date_range = f"{start_date.strftime('%B %d, %Y')} - {end_date.strftime('%B %d, %Y')}"
    
    # Fit model
    model = fit_sarimax_model(df, series_id, target_col, exog_vars, seasonal_period=seasonal_period)
    
    # Generate reports
    reports, report_rows, monthly_data, correlation_colors = calculate_monthly_report(
        df, series_id, model, start_date, end_date, target_col, exog_col, volume_col
    )
    
    if save_plots:
        plot_monthly_comparison(
            monthly_data, series_id, report_rows, correlation_colors, date_range, exog_col, target_col
        )
        
        # Filter data
        series_data = df[df['series_id'] == series_id].copy()
        series_data.set_index('date', inplace=True)
        series_data = series_data.sort_index()
        
        # Get interpretations
        interpretations = interpret_coefficients(model, exog_vars, target_col)
        
        # Generate plots
        plot_time_series_with_exog(series_data, series_id, interpretations, target_col, exog_col)
        plot_diagnostics(model, series_id)
        plot_model_fit(series_data, series_id, model, target_col)
    
    # Save model results if requested
    saved_files = None
    if save_model_results:
        # Call the save_model_results function (defined earlier in this module)
        saved_files = globals()['save_model_results'](
            model, series_id, exog_vars, target_col,
            output_dir=model_output_dir,
            series_data=series_data,
            report_rows=report_rows
        )
        
    if saved_files is None:
        return reports, report_rows, model
    else:
        return reports, report_rows, model, saved_files


def main(df=None, days_lookback=150, exog_vars=None, min_data_points=60, 
         target_col='target', exog_col='exog_var_1', volume_col='volume', seasonal_period='auto',
         save_model_results=True, model_output_dir='model_results'):
    """
    Main function to analyze all time series in the dataset.
    
    Parameters:
    -----------
    df : pd.DataFrame, optional
        Time series data. If None, generates synthetic data.
    days_lookback : int
        Number of days to look back for analysis. This parameter controls the time window
        used for model fitting and reporting. For daily data, a value of 150 means analyzing
        the last 150 days. For monthly data, you would typically use a smaller number (e.g., 
        12-24 months). This helps focus the analysis on recent trends while ensuring sufficient
        data for reliable model estimation.
    exog_vars : list of str
        List of exogenous variable column names
    min_data_points : int
        Minimum number of data points required for analysis. SARIMAX models require sufficient
        data to reliably estimate parameters. Too few observations can lead to overfitting or
        unreliable coefficient estimates. For daily data, 60 points (about 2 months) is a
        reasonable minimum. For monthly data, you might use 12-24 points (1-2 years) as a
        minimum. This parameter filters out series with insufficient historical data.
    target_col : str
        Name of target variable column
    exog_col : str
        Name of primary exogenous variable column
    volume_col : str
        Name of volume column
    seasonal_period : int, optional
        Seasonal period for SARIMAX model. If None, automatically detects based on data frequency.
        Use 7 for daily data, 12 for monthly data. If not provided, will auto-detect.
    save_model_results : bool
        Whether to save model results in JSON, pickle, and text formats. Default is True.
    model_output_dir : str
        Directory to save model results. Default is 'model_results'.
    
    Returns:
    --------
    dict
        Dictionary of results for each series
    """
    if df is None:
        print("Generating synthetic daily time series data with economic characteristics...")
        df = generate_synthetic_daily_data(n_days=365, n_series=1)
        print(f"Generated economic time series data for {df['series_id'].nunique()} series")
    
    if exog_vars is None:
        exog_vars = [exog_col]
        
    df['date'] = pd.to_datetime(df['date'])
    series_ids = df['series_id'].unique()
    
    results = {}
    for series_id in series_ids:
        series_data = df[df['series_id'] == series_id]
        if len(series_data) < min_data_points:
            print(f"Skipping {series_id}: insufficient data points ({len(series_data)} < {min_data_points})")
            continue
            
        print(f"\nAnalyzing {series_id}...")
        # Use the provided seasonal_period (default is 'auto' for automatic detection)
        detected_seasonal_period = seasonal_period
        
        result = analyze_series(
            df, series_id, days_lookback, exog_vars, target_col, exog_col, volume_col,
            seasonal_period=detected_seasonal_period,
            save_model_results=save_model_results,
            model_output_dir=model_output_dir
        )
        
        # Handle both return formats (with or without saved_files)
        if len(result) == 4:
            reports, report_rows, model, saved_files = result
        else:
            reports, report_rows, model = result
        
        if reports:
            results[series_id] = {
                'reports': reports,
                'report_rows': report_rows,
                'model': model
            }
            
            # Print reports
            print(f"\nSeries: {series_id}")
            for report in reports:
                print(report)
            print("\nReport Summary:")
            report_df = pd.DataFrame(report_rows)
            print(report_df)
    
    return results


if __name__ == "__main__":
    # Generate synthetic data and run analysis
    print("=" * 60)
    print("Generic SARIMAX Time Series Analysis")
    print("=" * 60)
    
    # Configure analysis parameters
    analysis_params = {
        'days_lookback': 150,
        'exog_vars': ['exog_var_1'],
        'min_data_points': 60,
        'target_col': 'target',
        'exog_col': 'exog_var_1',
        'volume_col': 'volume'
    }
    
    print("\nNote: All plots will be saved to the 'plots' folder.")
    print("Model results will be saved to the 'model_results' folder (enabled by default).")
    print("Generated plot files:")
    print("  - plots/{series_id}_Monthly_Comparison_{timestamp}.png")
    print("  - plots/{series_id}_Daily_TimeSeries_{timestamp}.png")
    print("  - plots/{series_id}_Diagnostics_{timestamp}.png")
    print("  - plots/{series_id}_ModelFit_{timestamp}.png")
    print()
    
    results = main(**analysis_params)
    
    print(f"\n{'=' * 60}")
    print(f"Analysis complete. Processed {len(results)} time series.")
    print(f"All plots have been saved to the 'plots' folder.")
    print(f"Model results have been saved to the 'model_results' folder.")
    print(f"{'=' * 60}")
