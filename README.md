# Stock Price Time Series Analysis - ARIMA Modeling

## Project Overview
This project implements comprehensive time series analysis for stock price modeling using Autoregressive (AR), Moving Average (MA), and ARMA models. The analysis focuses on understanding temporal dependencies in financial data, selecting optimal model parameters, and evaluating forecasting performance.

## Objectives Achieved
- ✅ AR, MA, and ARMA model implementation
- ✅ ACF and PACF analysis for lag selection
- ✅ Optimal parameter selection using AIC/BIC
- ✅ Model diagnostics and residual analysis
- ✅ Forecasting and cross-validation
- ✅ Multi-stock comparative analysis

## Project Structure
```
stock_time_series/
├── data_utils.py          # Data acquisition and preprocessing
├── arima_models.py        # ARIMA modeling and analysis
├── main.py               # Main execution script
├── requirements.txt      # Project dependencies
└── README.md            # This documentation
```

## Installation
```bash
# Navigate to the project directory
cd stock_time_series

# Install dependencies
pip install -r requirements.txt
```

## Dependencies
- numpy: Numerical computations
- pandas: Data manipulation and analysis
- matplotlib: Data visualization
- statsmodels: Statistical modeling (ARIMA, ACF/PACF)
- scikit-learn: Machine learning utilities
- yfinance: Yahoo Finance data fetching
- seaborn: Enhanced visualizations

## Usage

### Quick Start
```bash
python main.py
```

### Individual Components

#### 1. Data Acquisition
```python
from data_utils import StockDataManager

# Initialize data manager
data_manager = StockDataManager(ticker='AAPL')

# Fetch historical data
data = data_manager.fetch_data()

# Preprocess data
price_series = data_manager.preprocess_data()
```

#### 2. Stationarity Testing
```python
# Test for stationarity
stationarity_results = data_manager.test_stationarity()

# Make series stationary if needed
if not stationarity_results['is_stationary']:
    stationary_series = data_manager.make_stationary()
```

#### 3. ACF/PACF Analysis
```python
from arima_models import ARIMAAnalyzer

analyzer = ARIMAAnalyzer(price_series, 'AAPL')

# Plot ACF and PACF
analyzer.plot_acf_pacf()

# Get ACF/PACF values
acf_vals, pacf_vals = analyzer.get_acf_pacf_values()
```

#### 4. ARIMA Model Fitting
```python
# Fit specific models
analyzer.fit_arima_model((1, 0, 0), 'AR(1)')  # AR model
analyzer.fit_arima_model((0, 0, 1), 'MA(1)')  # MA model
analyzer.fit_arima_model((1, 0, 1), 'ARMA(1,1)')  # ARMA model

# Automatic model selection
suggestions = analyzer.suggest_arima_orders()
best_order = suggestions['best_order']
```

#### 5. Model Evaluation
```python
# Compare models
comparison = analyzer.compare_models()

# Analyze residuals
analyzer.analyze_residuals('ARMA(1,1)')

# Cross-validation
cv_results = analyzer.cross_validate_arima((1, 0, 1))
```

#### 6. Forecasting
```python
# Generate forecasts
forecast = analyzer.forecast('ARMA(1,1)', steps=30)

# Plot forecast
analyzer.plot_forecast('ARMA(1,1)', steps=30)
```

## Key Features

### Data Acquisition and Preprocessing
- Fetch historical stock data from Yahoo Finance
- Handle missing values and data cleaning
- Date indexing and time series formatting

### Stationarity Analysis
- Augmented Dickey-Fuller (ADF) test
- Rolling statistics visualization
- Automatic differencing for non-stationary series

### ACF/PACF Analysis
- Autocorrelation Function (ACF) plots
- Partial Autocorrelation Function (PACF) plots
- Lag significance analysis for model order selection

### ARIMA Modeling
- Pure AR models (AR(p))
- Pure MA models (MA(q))
- ARMA models (ARMA(p,q))
- Automatic order selection using AIC/BIC

### Model Diagnostics
- Residual analysis and visualization
- Ljung-Box test for autocorrelation
- Shapiro-Wilk test for normality
- Q-Q plots for distribution checking

### Forecasting and Validation
- Multi-step ahead forecasting
- Time series cross-validation
- Performance metrics (MSE, MAE)
- Forecast visualization

### Multi-Stock Analysis
- Comparative analysis across multiple stocks
- Automated batch processing
- Summary reports and rankings

## Model Types Explained

### Autoregressive (AR) Models
- Model current values based on past values
- Order p determined by PACF analysis
- Suitable when recent values strongly correlate with past values

### Moving Average (MA) Models
- Model current values based on past forecast errors
- Order q determined by ACF analysis
- Suitable when series shows short-term dependencies

### ARMA Models
- Combine AR and MA components
- Most flexible for financial time series
- Balances autoregressive and moving average effects

## Output Files
- Model comparison reports
- Diagnostic plots (ACF/PACF, residuals, Q-Q plots)
- Forecast visualizations
- Cross-validation results

## Performance Metrics
- AIC (Akaike Information Criterion)
- BIC (Bayesian Information Criterion)
- MSE (Mean Squared Error)
- MAE (Mean Absolute Error)

## Technical Implementation
- Uses statsmodels for robust ARIMA implementation
- Implements proper time series cross-validation
- Includes comprehensive error handling
- Optimized for financial time series analysis

## Best Practices
1. Always test for stationarity before modeling
2. Use ACF/PACF plots to guide initial model selection
3. Compare multiple models using AIC/BIC
4. Validate models using residual diagnostics
5. Use cross-validation for robust performance estimation
6. Retrain models periodically with new data

## Limitations and Considerations
- ARIMA models assume linear relationships
- May not capture non-linear patterns in stock prices
- External factors (news, economic events) not included
- Past performance doesn't guarantee future results
- Financial markets are inherently unpredictable

## Future Enhancements
- Integration with external economic indicators
- Machine learning hybrid models (ARIMA + LSTM)
- Real-time forecasting capabilities
- Portfolio optimization integration
- Risk management metrics (VaR, CVaR)
