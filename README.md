# Generic SARIMAX Time Series Analysis Tool

A Python tool for fitting SARIMAX (Seasonal AutoRegressive Integrated Moving Average with eXogenous variables) models to time series data. This tool generates synthetic daily time series data for demonstration and analysis purposes.

## Features

- **Synthetic Data Generation**: Automatically generates realistic daily time series data with trends, seasonality, and ARIMA structure
- **SARIMAX Modeling**: Fits SARIMAX models with automatic parameter grid search
- **Monthly Reporting**: Generates monthly comparison reports between exogenous variables and target variables
- **Visualizations**: Creates diagnostic plots, model fit plots, and time series visualizations
- **Model Interpretation**: Provides statistical interpretations of model coefficients

## Installation

1. Clone this repository or download the files.

2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Requirements

- Python 3.8+
- pandas >= 2.0.0
- numpy >= 1.24.0
- matplotlib >= 3.7.0
- statsmodels >= 0.14.0
- scipy >= 1.10.0

## Usage

### Basic Usage

Run the script directly to generate synthetic data and perform analysis:

```bash
python sarimax_test.py
```

This will:
1. Generate synthetic daily time series data with economic characteristics (1 series over 365 days)
2. Fit SARIMAX models to the series
3. Generate monthly reports and visualizations
4. Display diagnostic plots

### Custom Usage

You can also import the functions and use them with your own data:

```python
from sarimax_test import (
    generate_synthetic_daily_data,
    fit_sarimax_model,
    analyze_series,
    main
)

# Generate custom synthetic data
df = generate_synthetic_daily_data(
    n_days=500,
    n_series=5,
    start_date='2023-01-01',
    seed=123
)

# Analyze a specific series
reports, report_rows, model = analyze_series(
    df=df,
    series_id='series_1',
    days_lookback=180,
    exog_vars=['exog_var_1', 'exog_var_2'],
    target_col='target',
    exog_col='exog_var_1',
    volume_col='volume',
    save_plots=True
)

# Or analyze all series
results = main(
    df=df,
    days_lookback=150,
    exog_vars=['exog_var_1'],
    min_data_points=60
)
```

## Data Structure

The synthetic data includes economic time series with realistic patterns:

**Daily Data:**
- `series_id`: Identifier for the time series (default: 'series_1')
- `date`: Daily date index
- `target`: Daily revenue/sales (economic output) - depends on economic conditions
- `exog_var_1`: Economic Activity Index (GDP-like indicator) - includes business cycles and trends
- `exog_var_2`: Consumer Confidence Index - responds to business cycles
- `volume`: Transaction volume - correlated with revenue

**Monthly Data:**
- `series_id`: Identifier for the time series (default: 'series_1')
- `date`: Monthly date index
- `target`: Monthly GDP growth rate (annualized %) - depends on inflation and unemployment
- `exog_var_1`: Inflation rate (CPI-like, %) - includes business cycle effects
- `exog_var_2`: Unemployment rate (%) - counter-cyclical with business cycles
- `volume`: Economic Activity Index - correlated with GDP growth

The synthetic data includes realistic economic features:
- **Business cycles**: 4-7 year economic expansion/recession patterns
- **Economic growth trends**: Moderate positive growth over time
- **Seasonal patterns**: Weekly (daily) or quarterly/annual (monthly) seasonality
- **Economic relationships**: Variables respond to each other (e.g., GDP responds to unemployment and inflation)
- **Realistic volatility**: Economic shocks and normal variation

## Functions

### Data Generation

- `generate_synthetic_daily_data()`: Generates synthetic daily time series data with realistic patterns
- `generate_synthetic_monthly_data()`: Generates synthetic monthly time series data with realistic patterns

### Modeling

- `fit_sarimax_model()`: Fits a SARIMAX model to time series data with automatic parameter selection and **automatic seasonality detection**. By default, uses `seasonal_period='auto'` to detect seasonality from the data using ACF analysis
- `detect_seasonality()`: Automatically detects seasonal period from time series data using autocorrelation function (ACF) analysis
- `interpret_coefficients()`: Provides statistical interpretations of model coefficients

### Analysis

- `analyze_series()`: Performs complete analysis on a single time series
- `calculate_monthly_report()`: Generates monthly comparison reports
- `main()`: Main function to analyze all time series in a dataset

### Model Results Export

- `extract_model_results()`: Extracts comprehensive model information into a structured dictionary
- `save_model_results()`: Saves model results in multiple formats (JSON, pickle, text) for LLM interpretation

### Visualization

- `plot_monthly_comparison()`: Creates monthly comparison plots with summary tables
- `plot_time_series_with_exog()`: Plots target and exogenous variables on dual y-axes
- `plot_diagnostics()`: Generates diagnostic plots (residuals, ACF, PACF, Q-Q plot)
- `plot_model_fit()`: Plots actual vs fitted values

## Output

The tool generates several outputs:

1. **Console Reports**: Monthly analysis reports printed to console
2. **Plot Images**: All plots are automatically saved to the `plots/` folder as PNG files with timestamps:
   - `plots/{series_id}_Monthly_Comparison_{timestamp}.png` - Monthly comparison with summary table
   - `plots/{series_id}_Daily_TimeSeries_{timestamp}.png` - Daily time series with exogenous variables
   - `plots/{series_id}_Diagnostics_{timestamp}.png` - Model diagnostic plots (residuals, ACF, PACF, Q-Q plot)
   - `plots/{series_id}_ModelFit_{timestamp}.png` - Actual vs fitted values comparison
3. **Model Results** (optional): When `save_model_results=True`, saves to the `model_results/` folder:
   - `model_results/{series_id}_{timestamp}_results.json`: Structured JSON file with all model information for LLM consumption
   - `model_results/{series_id}_{timestamp}_model.pkl`: Pickle file containing the full model object for later reloading
   - `model_results/{series_id}_{timestamp}_summary.txt`: Human-readable text summary of model results
   - `model_results/{series_id}_{timestamp}_optimal_parameters.json`: Clean JSON file with optimal SARIMAX parameters (p, d, q, P, D, Q, s) selected by grid search

## Saving Model Results for LLM Interpretation

The tool can save model results in formats optimized for LLM analysis and interpretation. This is useful for generating automated summaries, insights, and reports.

### Basic Usage

```python
from sarimax_test import analyze_series, generate_synthetic_daily_data

# Generate data
df = generate_synthetic_daily_data(n_days=365, n_series=1)

# Analyze with model saving enabled
reports, report_rows, model, saved_files = analyze_series(
    df=df,
    series_id='series_1',
    days_lookback=150,
    exog_vars=['exog_var_1'],
    save_model_results=True,  # Enable saving
    model_output_dir='model_results'  # Output directory
)

# saved_files contains paths to saved files:
# - saved_files['json']: Path to JSON file
# - saved_files['pickle']: Path to pickle file
# - saved_files['summary']: Path to text summary
# - saved_files['parameters']: Path to optimal parameters JSON file
```

### JSON Format for LLMs

The JSON file contains structured data that LLMs can easily parse and interpret:

```json
{
  "model_info": {
    "series_id": "series_1",
    "target_variable": "target",
    "exogenous_variables": ["exog_var_1"],
    "model_type": "SARIMAX",
    "model_order": "...",
    "seasonal_order": "..."
  },
  "fit_statistics": {
    "aic": 1234.56,
    "bic": 1256.78,
    "log_likelihood": -600.0,
    "n_observations": 365,
    "n_parameters": 8
  },
  "coefficients": {
    "exog_var_1": {
      "value": 0.345,
      "p_value": 0.001,
      "is_significant": true,
      "interpretation": "For every 1 unit increase in exog_var_1, target changes by 0.345 units..."
    }
  },
  "residual_statistics": {
    "mean": 0.0,
    "std": 5.2,
    "skewness": 0.1,
    "kurtosis": 2.8
  },
  "data_summary": {...},
  "model_summary_text": "..."
}
```

### Using Saved Results with LLMs

You can load the JSON file and provide it to an LLM for interpretation:

```python
import json

# Load results
with open('model_results/series_1_20240101_120000_results.json', 'r') as f:
    model_results = json.load(f)

# Create a prompt for LLM
prompt = f"""
Analyze this SARIMAX model and provide a comprehensive interpretation:

Model Information:
- Series: {model_results['model_info']['series_id']}
- Target Variable: {model_results['model_info']['target_variable']}
- AIC: {model_results['fit_statistics']['aic']:.2f}
- BIC: {model_results['fit_statistics']['bic']:.2f}

Key Coefficients:
{json.dumps(model_results['coefficients'], indent=2)}

Residual Statistics:
{json.dumps(model_results['residual_statistics'], indent=2)}

Please provide:
1. Model quality assessment
2. Interpretation of significant coefficients
3. Business insights and recommendations
4. Model limitations and assumptions
"""

# Send to LLM (example with Google Gemini)
import google.generativeai as genai

# Configure Gemini API
genai.configure(api_key="YOUR_API_KEY")
model = genai.GenerativeModel('gemini-pro')

# Generate interpretation
response = model.generate_content(prompt)
print(response.text)
```

### Optimal Parameters File

The optimal parameters file contains the SARIMAX parameters selected by grid search:

```json
{
  "series_id": "series_1",
  "target_variable": "target",
  "exogenous_variables": ["exog_var_1"],
  "optimal_arima_order": {
    "p": 1,
    "d": 1,
    "q": 1,
    "notation": "SARIMA(1,1,1)"
  },
  "optimal_seasonal_order": {
    "P": 1,
    "D": 1,
    "Q": 1,
    "s": 7,
    "notation": "(1,1,1,7)"
  },
  "full_notation": "SARIMA(1,1,1)(1,1,1,7)",
  "aic_at_optimal": 1234.56,
  "timestamp": "2024-01-01T12:00:00"
}
```

This file makes it easy to:
- Quickly see which parameters were selected
- Reproduce the model with the same parameters
- Compare parameters across different series
- Document model specifications

### Reloading Saved Models

To reload a saved model for predictions or further analysis:

```python
import pickle
import json

# Load the model
with open('model_results/series_1_20240101_120000_model.pkl', 'rb') as f:
    loaded_model = pickle.load(f)

# Load optimal parameters
with open('model_results/series_1_20240101_120000_optimal_parameters.json', 'r') as f:
    params = json.load(f)
    print(f"Model: {params['full_notation']}")
    print(f"AIC: {params['aic_at_optimal']:.2f}")

# Use the model for predictions
# forecasts = loaded_model.forecast(steps=10)
```

## Model Parameters

The SARIMAX model uses a grid search to find optimal parameters:

- **ARIMA order (p, d, q)**: Range from 0 to 2 for each parameter
- **Seasonal order (P, D, Q, s)**: Range from 0 to 2 for seasonal parameters, with s=7 for weekly seasonality
- **Selection criterion**: AIC (Akaike Information Criterion)

## Understanding Key Parameters

### `min_data_points`
This parameter sets the minimum number of observations required before a time series is analyzed. SARIMAX models need sufficient data to reliably estimate parameters. Too few observations can lead to:
- Overfitting (model fits noise rather than signal)
- Unreliable coefficient estimates
- Poor out-of-sample predictions

**Recommended values:**
- **Daily data**: 60 points (about 2 months) minimum, 90-120 preferred
- **Monthly data**: 12-18 points (1-1.5 years) minimum, 24-36 preferred
- **Quarterly data**: 8-12 points (2-3 years) minimum

### `days_lookback`
This parameter controls the time window used for model fitting and reporting. It helps focus analysis on recent trends while ensuring sufficient data for reliable estimation.

**Recommended values:**
- **Daily data**: 90-180 days (3-6 months) for recent trends
- **Monthly data**: Use 12-24 months (convert to days: 12 months ≈ 365 days, 24 months ≈ 730 days)
- **Quarterly data**: Use 8-12 quarters (convert to days accordingly)

**Why it matters:** Using too much historical data can include outdated patterns, while too little data reduces model reliability. This parameter balances recency with statistical power.

## Adapting to Monthly Data

The tool is designed for daily data by default, but can easily be adapted for monthly time series. Here's how:

### Option 1: Use the Monthly Data Generator

```python
from sarimax_test import generate_synthetic_monthly_data, main, analyze_series

# Generate monthly synthetic data
df = generate_synthetic_monthly_data(
    n_months=60,  # 5 years of monthly data
    n_series=3,
    start_date='2019-01-01',
    seed=42
)

# Analyze with monthly seasonality (12 months = annual seasonality)
# Note: seasonal_period will be auto-detected, but you can also specify it explicitly
results = main(
    df=df,
    days_lookback=730,  # ~24 months in days
    exog_vars=['exog_var_1'],
    min_data_points=18,  # 18 months minimum
    seasonal_period=12  # Optional: explicitly set annual seasonality for monthly data
)
```

### Option 2: Load Your Own Monthly Data

```python
import pandas as pd
from sarimax_test import fit_sarimax_model, analyze_series

# Load your monthly data
# Ensure your DataFrame has: 'series_id', 'date', 'target', and exogenous variables
df = pd.read_csv('your_monthly_data.csv')
df['date'] = pd.to_datetime(df['date'])

# Analyze with explicit seasonal period
reports, report_rows, model = analyze_series(
    df=df,
    series_id='your_series_id',
    days_lookback=730,  # ~24 months
    exog_vars=['exog_var_1', 'exog_var_2'],
    seasonal_period=12,  # Critical: set to 12 for monthly data
    min_data_points=18
)
```

### Key Changes for Monthly Data

1. **Seasonal Period**: The model will automatically detect seasonality, but you can also specify it:
   ```python
   # Automatic detection (recommended)
   model = fit_sarimax_model(df, series_id, seasonal_period='auto')
   
   # Or explicitly set for monthly data
   model = fit_sarimax_model(df, series_id, seasonal_period=12)
   ```

2. **Minimum Data Points**: Increase `min_data_points` to at least 12-18 for monthly data
   ```python
   min_data_points=18  # 18 months minimum
   ```

3. **Lookback Period**: Adjust `days_lookback` to represent months in days
   ```python
   days_lookback=365   # ~12 months
   days_lookback=730   # ~24 months
   ```

4. **Data Frequency**: Ensure your date column uses monthly frequency
   ```python
   # If loading monthly data, ensure dates are month-end or month-start
   df['date'] = pd.to_datetime(df['date'])
   # Or create monthly date range:
   dates = pd.date_range(start='2020-01-01', periods=60, freq='MS')  # MS = Month Start
   ```

### Example: Complete Monthly Analysis

```python
from sarimax_test import generate_synthetic_monthly_data, main

# Generate 5 years of monthly data
df = generate_synthetic_monthly_data(n_months=60, n_series=2)

# Run analysis with monthly parameters
results = main(
    df=df,
    days_lookback=730,      # 24 months in days
    exog_vars=['exog_var_1'],
    min_data_points=18,     # Require at least 18 months of data
    target_col='target',
    exog_col='exog_var_1'
)

# The model will automatically detect monthly frequency and use seasonal_period=12
```

### Automatic Seasonality Detection

The tool now **automatically detects seasonality** from your data by default! You no longer need to specify the seasonal period manually.

**How it works:**
- Uses Autocorrelation Function (ACF) analysis to identify seasonal patterns
- Checks for common seasonal periods (7, 12, 52, 4, 30, 365, etc.)
- Scores each candidate period based on ACF peaks at seasonal lags
- Falls back to data frequency inference if ACF analysis is inconclusive
- Prints the detected seasonal period when running the analysis

**Usage:**
```python
# Automatic detection (default)
model = fit_sarimax_model(df, series_id, seasonal_period='auto')

# Or explicitly specify
model = fit_sarimax_model(df, series_id, seasonal_period=12)

# Or disable seasonality
model = fit_sarimax_model(df, series_id, seasonal_period=None)
```

**Common Seasonal Periods (for reference):**
- **Daily data**: Typically 7 (weekly seasonality)
- **Weekly data**: Typically 52 (annual seasonality)
- **Monthly data**: Typically 12 (annual seasonality)
- **Quarterly data**: Typically 4 (annual seasonality)
- **No seasonality**: `seasonal_period=1` or `None`

## Customization

You can customize the analysis by modifying parameters:

- `n_days` / `n_months`: Number of time periods of data to generate
- `n_series`: Number of different time series
- `days_lookback`: Number of days to include in analysis (see explanation above)
- `exog_vars`: List of exogenous variable column names
- `target_col`: Name of target variable column
- `min_data_points`: Minimum data points required for analysis (see explanation above)
- `seasonal_period`: Seasonal period for SARIMAX model (7 for daily, 12 for monthly)

## Example Output

```
============================================================
Generic SARIMAX Time Series Analysis
============================================================
Generating synthetic daily time series data...
Generated data for 3 time series

Analyzing series_1...

Series: series_1
For the month starting 2024-01-01 we saw a 2.34% change in exog_var_1...
...
```

## Notes

- The tool uses synthetic data by default for demonstration purposes
- You can replace the synthetic data generation with your own data loading function
- All plots use matplotlib's default font
- The model automatically handles missing values using forward fill and backward fill
- The `main()` function automatically detects data frequency (daily vs monthly) and sets the seasonal period accordingly
- For explicit control, you can pass `seasonal_period` parameter directly to `fit_sarimax_model()` or `analyze_series()`

## License

This tool is provided as-is for time series analysis purposes.

