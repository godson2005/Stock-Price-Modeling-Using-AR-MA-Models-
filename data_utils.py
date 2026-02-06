"""
Data Acquisition and Preprocessing for Stock Time Series Analysis
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
import warnings
warnings.filterwarnings('ignore')

class StockDataManager:
    """Manages stock data acquisition, preprocessing, and stationarity testing"""

    def __init__(self, ticker='AAPL', start_date=None, end_date=None):
        """
        Initialize StockDataManager

        Parameters:
        ticker (str): Stock ticker symbol (default: 'AAPL')
        start_date (str): Start date in 'YYYY-MM-DD' format
        end_date (str): End date in 'YYYY-MM-DD' format
        """
        self.ticker = ticker
        self.start_date = start_date or (datetime.now() - timedelta(days=365*2)).strftime('%Y-%m-%d')
        self.end_date = end_date or datetime.now().strftime('%Y-%m-%d')
        self.data = None
        self.price_series = None

    def fetch_data(self):
        """Fetch historical stock data using yfinance"""
        print(f"Fetching data for {self.ticker} from {self.start_date} to {self.end_date}")

        try:
            stock = yf.Ticker(self.ticker)
            self.data = stock.history(start=self.start_date, end=self.end_date)

            if self.data.empty:
                raise ValueError(f"No data found for ticker {self.ticker}")

            print(f"Successfully fetched {len(self.data)} data points")
            return self.data

        except Exception as e:
            print(f"Error fetching data: {e}")
            return None

    def preprocess_data(self, price_column='Close'):
        """
        Preprocess the data for time series analysis

        Parameters:
        price_column (str): Column to use for analysis (default: 'Close')
        """
        if self.data is None:
            print("No data available. Please fetch data first.")
            return None

        # Extract price series
        self.price_series = self.data[price_column].copy()

        # Handle missing values
        self.price_series = self.price_series.dropna()

        # Ensure datetime index
        if not isinstance(self.price_series.index, pd.DatetimeIndex):
            self.price_series.index = pd.to_datetime(self.price_series.index)

        print(f"Preprocessed data: {len(self.price_series)} observations")
        print(f"Date range: {self.price_series.index.min()} to {self.price_series.index.max()}")

        return self.price_series

    def test_stationarity(self, series=None, significance_level=0.05):
        """
        Test for stationarity using Augmented Dickey-Fuller test

        Parameters:
        series (pd.Series): Time series to test (default: self.price_series)
        significance_level (float): Significance level for the test

        Returns:
        dict: Test results
        """
        if series is None:
            series = self.price_series

        if series is None:
            print("No series available for stationarity test")
            return None

        # Perform Augmented Dickey-Fuller test
        result = adfuller(series, autolag='AIC')

        test_statistic = result[0]
        p_value = result[1]
        critical_values = result[4]

        # Determine stationarity
        is_stationary = p_value < significance_level

        results = {
            'test_statistic': test_statistic,
            'p_value': p_value,
            'critical_values': critical_values,
            'is_stationary': is_stationary,
            'significance_level': significance_level
        }

        return results

    def make_stationary(self, series=None, method='difference'):
        """
        Transform non-stationary series to stationary

        Parameters:
        series (pd.Series): Time series to transform
        method (str): Transformation method ('difference', 'log_difference')

        Returns:
        pd.Series: Stationary series
        """
        if series is None:
            series = self.price_series

        if method == 'difference':
            stationary_series = series.diff().dropna()
        elif method == 'log_difference':
            stationary_series = np.log(series).diff().dropna()
        else:
            raise ValueError(f"Unknown method: {method}")

        return stationary_series

    def plot_price_series(self, figsize=(12, 6)):
        """Plot the price series"""
        if self.price_series is None:
            print("No price series available. Please preprocess data first.")
            return

        plt.figure(figsize=figsize)
        plt.plot(self.price_series.index, self.price_series.values)
        plt.title(f'{self.ticker} Stock Price')
        plt.xlabel('Date')
        plt.ylabel('Price ($)')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    def plot_stationarity_test(self, series=None, figsize=(12, 8)):
        """Plot series with rolling statistics and ADF test results"""
        if series is None:
            series = self.price_series

        if series is None:
            print("No series available for plotting")
            return

        # Calculate rolling statistics
        rolling_mean = series.rolling(window=30).mean()
        rolling_std = series.rolling(window=30).std()

        # Perform stationarity test
        test_results = self.test_stationarity(series)

        # Create subplots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize)

        # Plot original series with rolling statistics
        ax1.plot(series.index, series.values, label='Original')
        ax1.plot(rolling_mean.index, rolling_mean.values, label='Rolling Mean (30 days)', color='red')
        ax1.plot(rolling_std.index, rolling_std.values, label='Rolling Std (30 days)', color='green')
        ax1.set_title(f'{self.ticker} Price Series - Stationarity Analysis')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot ACF and PACF would be added in analysis module
        ax2.text(0.1, 0.8, f'ADF Test Statistic: {test_results["test_statistic"]:.4f}', fontsize=12)
        ax2.text(0.1, 0.6, f'p-value: {test_results["p_value"]:.4f}', fontsize=12)
        ax2.text(0.1, 0.4, f'Stationary: {"Yes" if test_results["is_stationary"] else "No"}', fontsize=12)
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        ax2.axis('off')

        plt.tight_layout()
        plt.show()

def get_sample_stocks():
    """Get a list of sample stock tickers for analysis"""
    return [
        'AAPL',  # Apple Inc.
        'GOOGL', # Alphabet Inc.
        'MSFT',  # Microsoft Corporation
        'AMZN',  # Amazon.com Inc.
        'TSLA',  # Tesla Inc.
        'NVDA',  # NVIDIA Corporation
    ]
