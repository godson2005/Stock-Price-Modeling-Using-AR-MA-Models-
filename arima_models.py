"""
ARIMA Modeling for Stock Price Time Series Analysis
Implements AR, MA, and ARMA models with ACF/PACF analysis and model evaluation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

class ARIMAAnalyzer:
    """Comprehensive ARIMA modeling class for stock price analysis"""

    def __init__(self, series, ticker='STOCK'):
        """
        Initialize ARIMA Analyzer

        Parameters:
        series (pd.Series): Time series data
        ticker (str): Stock ticker for labeling
        """
        self.series = series
        self.ticker = ticker
        self.models = {}
        self.results = {}

    def plot_acf_pacf(self, lags=40, figsize=(12, 8)):
        """
        Plot ACF and PACF for lag selection

        Parameters:
        lags (int): Number of lags to plot
        figsize (tuple): Figure size
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize)

        # ACF plot
        plot_acf(self.series, lags=lags, ax=ax1, title=f'{self.ticker} - Autocorrelation Function (ACF)')

        # PACF plot
        plot_pacf(self.series, lags=lags, ax=ax2, title=f'{self.ticker} - Partial Autocorrelation Function (PACF)')

        plt.tight_layout()
        plt.show()

    def get_acf_pacf_values(self, nlags=40):
        """
        Get ACF and PACF values for analysis

        Parameters:
        nlags (int): Number of lags

        Returns:
        tuple: (acf_values, pacf_values)
        """
        acf_values = acf(self.series, nlags=nlags)
        pacf_values = pacf(self.series, nlags=nlags)

        return acf_values, pacf_values

    def suggest_arima_orders(self, max_p=5, max_d=2, max_q=5, ic='aic'):
        """
        Suggest optimal ARIMA orders using grid search

        Parameters:
        max_p (int): Maximum AR order
        max_d (int): Maximum differencing order
        max_q (int): Maximum MA order
        ic (str): Information criterion ('aic' or 'bic')

        Returns:
        dict: Best orders and scores
        """
        best_score = float('inf')
        best_order = None
        results = []

        print(f"Searching for optimal ARIMA orders (max p={max_p}, d={max_d}, q={max_q})...")

        for p in range(max_p + 1):
            for d in range(max_d + 1):
                for q in range(max_q + 1):
                    if p == 0 and d == 0 and q == 0:
                        continue

                    try:
                        model = ARIMA(self.series, order=(p, d, q))
                        fitted_model = model.fit()

                        if ic == 'aic':
                            score = fitted_model.aic
                        elif ic == 'bic':
                            score = fitted_model.bic
                        else:
                            raise ValueError(f"Unknown information criterion: {ic}")

                        results.append({
                            'order': (p, d, q),
                            'aic': fitted_model.aic,
                            'bic': fitted_model.bic,
                            'score': score
                        })

                        if score < best_score:
                            best_score = score
                            best_order = (p, d, q)

                    except:
                        continue

        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values('score')

        return {
            'best_order': best_order,
            'best_score': best_score,
            'all_results': results_df
        }

    def fit_arima_model(self, order, model_name=None):
        """
        Fit ARIMA model

        Parameters:
        order (tuple): (p, d, q) orders
        model_name (str): Name for the model

        Returns:
        fitted model
        """
        if model_name is None:
            model_name = f'ARIMA{order}'

        print(f"Fitting {model_name}...")

        try:
            model = ARIMA(self.series, order=order)
            fitted_model = model.fit()

            self.models[model_name] = fitted_model
            self.results[model_name] = {
                'order': order,
                'aic': fitted_model.aic,
                'bic': fitted_model.bic,
                'params': fitted_model.params,
                'converged': fitted_model.mle_retvals['converged']
            }

            print(f"✓ {model_name} fitted successfully")
            print(f"  AIC: {fitted_model.aic:.2f}, BIC: {fitted_model.bic:.2f}")

            return fitted_model

        except Exception as e:
            print(f"✗ Failed to fit {model_name}: {e}")
            return None

    def fit_multiple_models(self, orders_dict):
        """
        Fit multiple ARIMA models

        Parameters:
        orders_dict (dict): Dictionary of model names and orders
        """
        for name, order in orders_dict.items():
            self.fit_arima_model(order, name)

    def forecast(self, model_name, steps=30):
        """
        Generate forecasts from fitted model

        Parameters:
        model_name (str): Name of fitted model
        steps (int): Number of steps to forecast

        Returns:
        pd.Series: Forecasted values
        """
        if model_name not in self.models:
            print(f"Model {model_name} not found. Please fit the model first.")
            return None

        model = self.models[model_name]

        try:
            forecast = model.forecast(steps=steps)
            return forecast

        except Exception as e:
            print(f"Error generating forecast: {e}")
            return None

    def plot_forecast(self, model_name, steps=30, figsize=(12, 6)):
        """
        Plot actual vs forecasted values

        Parameters:
        model_name (str): Name of fitted model
        steps (int): Number of forecast steps
        figsize (tuple): Figure size
        """
        if model_name not in self.models:
            print(f"Model {model_name} not found.")
            return

        forecast = self.forecast(model_name, steps)

        if forecast is None:
            return

        plt.figure(figsize=figsize)

        # Plot historical data
        plt.plot(self.series.index, self.series.values, label='Historical', color='blue')

        # Plot forecast
        forecast_index = pd.date_range(start=self.series.index[-1], periods=steps+1, freq='D')[1:]
        plt.plot(forecast_index, forecast.values, label='Forecast', color='red', linestyle='--')

        plt.title(f'{self.ticker} - {model_name} Forecast')
        plt.xlabel('Date')
        plt.ylabel('Price ($)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    def analyze_residuals(self, model_name, figsize=(12, 8)):
        """
        Analyze model residuals for diagnostic checks

        Parameters:
        model_name (str): Name of fitted model
        figsize (tuple): Figure size
        """
        if model_name not in self.models:
            print(f"Model {model_name} not found.")
            return

        model = self.models[model_name]
        residuals = model.resid

        # Create diagnostic plots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=figsize)

        # Residuals over time
        ax1.plot(residuals.index, residuals.values)
        ax1.set_title('Residuals Over Time')
        ax1.grid(True, alpha=0.3)

        # Residuals histogram
        ax2.hist(residuals, bins=30, alpha=0.7)
        ax2.set_title('Residuals Distribution')
        ax2.grid(True, alpha=0.3)

        # Q-Q plot
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=ax3)
        ax3.set_title('Q-Q Plot')

        # ACF of residuals
        plot_acf(residuals, lags=20, ax=ax4, title='Residuals ACF')

        plt.tight_layout()
        plt.show()

        # Statistical tests
        from statsmodels.stats.diagnostic import acorr_ljungbox

        # Ljung-Box test for autocorrelation
        lb_test = acorr_ljungbox(residuals, lags=[10], return_df=True)
        print(f"\nLjung-Box Test (lag=10):")
        print(f"Statistic: {lb_test['lb_stat'].iloc[0]:.4f}")
        print(f"P-value: {lb_test['lb_pvalue'].iloc[0]:.4f}")

        # Shapiro-Wilk test for normality
        from scipy.stats import shapiro
        shapiro_stat, shapiro_p = shapiro(residuals)
        print(f"\nShapiro-Wilk Test:")
        print(f"Statistic: {shapiro_stat:.4f}")
        print(f"P-value: {shapiro_p:.4f}")

    def compare_models(self):
        """
        Compare fitted models based on AIC and BIC

        Returns:
        pd.DataFrame: Model comparison results
        """
        if not self.results:
            print("No models fitted yet.")
            return None

        comparison_data = []
        for name, result in self.results.items():
            comparison_data.append({
                'Model': name,
                'Order': result['order'],
                'AIC': result['aic'],
                'BIC': result['bic'],
                'Converged': result['converged']
            })

        df = pd.DataFrame(comparison_data)
        df = df.sort_values('AIC')

        print("\nModel Comparison:")
        print(df.to_string(index=False))

        return df

    def cross_validate_arima(self, order, train_size=0.8, n_splits=5):
        """
        Perform time series cross-validation for ARIMA model

        Parameters:
        order (tuple): ARIMA order (p, d, q)
        train_size (float): Proportion of data for training
        n_splits (int): Number of cross-validation splits

        Returns:
        dict: CV results
        """
        n = len(self.series)
        train_end = int(n * train_size)

        mse_scores = []
        mae_scores = []

        for i in range(n_splits):
            # Rolling forecast origin
            split_point = train_end + i * (n - train_end) // n_splits

            if split_point >= n:
                break

            train_data = self.series[:split_point]
            test_data = self.series[split_point:split_point+1]  # One-step ahead

            try:
                model = ARIMA(train_data, order=order)
                fitted_model = model.fit()

                forecast = fitted_model.forecast(steps=1)
                mse = mean_squared_error([test_data.iloc[0]], [forecast.iloc[0]])
                mae = mean_absolute_error([test_data.iloc[0]], [forecast.iloc[0]])

                mse_scores.append(mse)
                mae_scores.append(mae)

            except:
                continue

        return {
            'mse_mean': np.mean(mse_scores),
            'mse_std': np.std(mse_scores),
            'mae_mean': np.mean(mae_scores),
            'mae_std': np.std(mae_scores),
            'n_folds': len(mse_scores)
        }
