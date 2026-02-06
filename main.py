"""
Main Execution Script for Stock Price Time Series Analysis
Demonstrates ARIMA modeling for stock price forecasting
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from data_utils import StockDataManager, get_sample_stocks
from arima_models import ARIMAAnalyzer
import warnings
warnings.filterwarnings('ignore')

def analyze_single_stock(ticker='AAPL', days_back=365*2):
    """
    Comprehensive analysis for a single stock

    Parameters:
    ticker (str): Stock ticker symbol
    days_back (int): Number of days of historical data
    """
    print("="*80)
    print(f"STOCK PRICE TIME SERIES ANALYSIS - {ticker}")
    print("="*80)

    # 1. Data Acquisition and Preprocessing
    print("\n1. Data Acquisition and Preprocessing...")
    data_manager = StockDataManager(ticker=ticker)

    # Fetch data
    raw_data = data_manager.fetch_data()
    if raw_data is None:
        print(f"Failed to fetch data for {ticker}")
        return None

    # Preprocess data
    price_series = data_manager.preprocess_data()
    if price_series is None:
        print(f"Failed to preprocess data for {ticker}")
        return None

    # Plot price series
    print("\n2. Price Series Visualization...")
    data_manager.plot_price_series()

    # Stationarity testing
    print("\n3. Stationarity Analysis...")
    stationarity_results = data_manager.test_stationarity()

    print("Augmented Dickey-Fuller Test Results:")
    print(f"Test Statistic: {stationarity_results['test_statistic']:.4f}")
    print(f"P-value: {stationarity_results['p_value']:.4f}")
    print(f"Is Stationary: {stationarity_results['is_stationary']}")

    # Make stationary if needed
    if not stationarity_results['is_stationary']:
        print("\nMaking series stationary using first differencing...")
        stationary_series = data_manager.make_stationary()
        analyzer_series = stationary_series
        print(f"Stationary series length: {len(stationary_series)}")
    else:
        analyzer_series = price_series

    # 4. ACF/PACF Analysis
    print("\n4. ACF/PACF Analysis for Lag Selection...")
    analyzer = ARIMAAnalyzer(analyzer_series, ticker)
    analyzer.plot_acf_pacf()

    # 5. Model Fitting
    print("\n5. ARIMA Model Fitting...")

    # Define models to fit
    models_to_fit = {
        'AR(1)': (1, 0, 0),
        'AR(2)': (2, 0, 0),
        'MA(1)': (0, 0, 1),
        'MA(2)': (0, 0, 2),
        'ARMA(1,1)': (1, 0, 1),
        'ARMA(2,1)': (2, 0, 1),
        'ARMA(1,2)': (1, 0, 2)
    }

    # Fit models
    analyzer.fit_multiple_models(models_to_fit)

    # Automatic model selection
    print("\n6. Automatic Model Selection...")
    suggestions = analyzer.suggest_arima_orders(max_p=3, max_d=1, max_q=3)
    best_order = suggestions['best_order']
    print(f"Suggested optimal order: {best_order}")

    # Fit best model
    best_model_name = f'Optimal_ARIMA{best_order}'
    analyzer.fit_arima_model(best_order, best_model_name)

    # 7. Model Comparison
    print("\n7. Model Comparison...")
    comparison_df = analyzer.compare_models()

    # 8. Best Model Analysis
    print("\n8. Best Model Diagnostics...")
    best_model = comparison_df.iloc[0]['Model']
    print(f"Best model: {best_model}")

    # Residual analysis
    analyzer.analyze_residuals(best_model)

    # Cross-validation
    print("\n9. Cross-Validation...")
    order = analyzer.results[best_model]['order']
    cv_results = analyzer.cross_validate_arima(order)

    print("Cross-Validation Results:")
    print(f"MSE: {cv_results['mse_mean']:.6f} (+/- {cv_results['mse_std']:.6f})")
    print(f"MAE: {cv_results['mae_mean']:.6f} (+/- {cv_results['mae_std']:.6f})")

    # 10. Forecasting
    print("\n10. Forecasting...")
    analyzer.plot_forecast(best_model, steps=30)

    print("\n" + "="*80)
    print(f"ANALYSIS COMPLETED FOR {ticker}")
    print("="*80)

    return analyzer

def multi_stock_comparison(tickers=None, top_n=3):
    """
    Compare ARIMA performance across multiple stocks

    Parameters:
    tickers (list): List of stock tickers
    top_n (int): Number of top models to show per stock
    """
    if tickers is None:
        tickers = get_sample_stocks()[:3]  # Limit to 3 for demo

    print("="*80)
    print("MULTI-STOCK ARIMA COMPARISON")
    print("="*80)

    results_summary = []

    for ticker in tickers:
        print(f"\nAnalyzing {ticker}...")
        try:
            analyzer = analyze_single_stock(ticker, days_back=365)

            if analyzer is not None and analyzer.results:
                # Get best model for this stock
                comparison_df = analyzer.compare_models()
                best_row = comparison_df.iloc[0]

                results_summary.append({
                    'Ticker': ticker,
                    'Best_Model': best_row['Model'],
                    'Order': best_row['Order'],
                    'AIC': best_row['AIC'],
                    'BIC': best_row['BIC'],
                    'Converged': best_row['Converged']
                })
            else:
                results_summary.append({
                    'Ticker': ticker,
                    'Best_Model': 'Failed',
                    'Order': None,
                    'AIC': None,
                    'BIC': None,
                    'Converged': False
                })

        except Exception as e:
            print(f"Error analyzing {ticker}: {e}")
            results_summary.append({
                'Ticker': ticker,
                'Best_Model': 'Error',
                'Order': None,
                'AIC': None,
                'BIC': None,
                'Converged': False
            })

    # Summary report
    summary_df = pd.DataFrame(results_summary)
    print("\n" + "="*80)
    print("MULTI-STOCK ANALYSIS SUMMARY")
    print("="*80)
    print(summary_df.to_string(index=False))

    # Find overall best performing model
    valid_results = summary_df[summary_df['AIC'].notna()]
    if not valid_results.empty:
        best_overall = valid_results.loc[valid_results['AIC'].idxmin()]
        print(f"\nOverall Best Model: {best_overall['Ticker']} - {best_overall['Best_Model']}")
        print(".2f")
        print(".2f")

    return summary_df

def main():
    """Main execution function"""
    print("STOCK PRICE TIME SERIES ANALYSIS WITH ARIMA MODELING")
    print("This project demonstrates AR, MA, and ARMA modeling for financial time series")

    # Single stock analysis
    print("\n" + "="*100)
    print("SINGLE STOCK ANALYSIS")
    print("="*100)

    # Analyze Apple stock
    analyzer = analyze_single_stock('AAPL')

    # Multi-stock comparison
    print("\n" + "="*100)
    print("MULTI-STOCK COMPARISON")
    print("="*100)

    multi_stock_comparison()

    print("\n" + "="*100)
    print("PROJECT DELIVERABLES COMPLETED:")
    print("✓ Data acquisition and preprocessing")
    print("✓ Stationarity testing and transformation")
    print("✓ ACF/PACF analysis for lag selection")
    print("✓ AR, MA, and ARMA model implementation")
    print("✓ Model evaluation using AIC/BIC")
    print("✓ Residual diagnostics and validation")
    print("✓ Forecasting and cross-validation")
    print("✓ Multi-stock comparative analysis")
    print("="*100)

if __name__ == "__main__":
    main()
