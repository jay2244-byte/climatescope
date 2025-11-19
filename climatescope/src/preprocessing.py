"""
Preprocessing Module for ClimateScope
Handles data cleaning, feature engineering, and anomaly detection.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, List, Optional
from scipy import stats, signal
from scipy.ndimage import label, gaussian_filter
from statsmodels.tsa.seasonal import seasonal_decompose
import warnings

from src.utils import fill_missing_values, calculate_moving_average, clip_outliers


class ClimateDataPreprocessor:
    """
    Comprehensive preprocessing for climate satellite data.
    """
    
    def __init__(self):
        """Initialize the preprocessor."""
        self.baseline_stats = {}
    
    def generate_ndvi_timeseries(self, ndvi_data: pd.DataFrame,
                                 fill_gaps: bool = True,
                                 smooth: bool = True,
                                 window: int = 7) -> pd.DataFrame:
        """
        Generate clean NDVI time series with gap filling and smoothing.
        
        Args:
            ndvi_data: DataFrame with 'date' and 'value' columns
            fill_gaps: Whether to fill missing values
            smooth: Whether to apply smoothing
            window: Window size for smoothing
        
        Returns:
            Processed DataFrame
        """
        df = ndvi_data.copy()
        
        # Ensure date is datetime
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        
        # Remove invalid NDVI values (valid range: -1 to 1)
        df.loc[(df['value'] < -1) | (df['value'] > 1), 'value'] = np.nan
        
        # Fill gaps if requested
        if fill_gaps:
            df['value'] = fill_missing_values(df['value'], method='linear')
        
        # Apply smoothing if requested
        if smooth:
            df['value_smoothed'] = calculate_moving_average(df['value'], window=window)
        else:
            df['value_smoothed'] = df['value']
        
        # Calculate rolling statistics
        df['rolling_mean_30d'] = df['value'].rolling(window=30, min_periods=1).mean()
        df['rolling_std_30d'] = df['value'].rolling(window=30, min_periods=1).std()
        
        return df
    
    def compute_temperature_anomalies(self, lst_data: pd.DataFrame,
                                     baseline_period: Optional[Tuple[str, str]] = None,
                                     method: str = 'difference') -> pd.DataFrame:
        """
        Compute temperature anomalies relative to baseline period.
        
        Args:
            lst_data: DataFrame with 'date' and 'value' columns (temperature in Celsius)
            baseline_period: Tuple of (start_date, end_date) for baseline
                           If None, uses first 2 years of data
            method: 'difference' or 'standardized' (z-score)
        
        Returns:
            DataFrame with anomaly column
        """
        df = lst_data.copy()
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        
        # Determine baseline period
        if baseline_period is None:
            baseline_start = df['date'].min()
            baseline_end = baseline_start + pd.DateOffset(years=2)
        else:
            baseline_start, baseline_end = baseline_period
            baseline_start = pd.to_datetime(baseline_start)
            baseline_end = pd.to_datetime(baseline_end)
        
        # Calculate baseline statistics
        baseline_mask = (df['date'] >= baseline_start) & (df['date'] <= baseline_end)
        baseline_data = df.loc[baseline_mask, 'value']
        
        baseline_mean = baseline_data.mean()
        baseline_std = baseline_data.std()
        
        self.baseline_stats['lst'] = {
            'mean': baseline_mean,
            'std': baseline_std,
            'period': (baseline_start, baseline_end)
        }
        
        # Calculate anomalies
        if method == 'difference':
            df['anomaly'] = df['value'] - baseline_mean
        elif method == 'standardized':
            df['anomaly'] = (df['value'] - baseline_mean) / baseline_std
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Flag significant anomalies (> 2 std deviations)
        df['is_anomaly'] = np.abs(df['anomaly']) > (2 * baseline_std)
        
        return df
    
    def detect_vegetation_loss(self, ndvi_data: pd.DataFrame,
                              threshold: float = -0.1,
                              min_duration: int = 30) -> pd.DataFrame:
        """
        Detect vegetation loss events based on NDVI decline.
        
        Args:
            ndvi_data: DataFrame with 'date' and 'value' columns
            threshold: NDVI decline threshold (negative value)
            min_duration: Minimum duration in days to consider as loss event
        
        Returns:
            DataFrame with vegetation loss indicators
        """
        df = ndvi_data.copy()
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        
        # Calculate NDVI change from rolling baseline
        df['baseline'] = df['value'].rolling(window=90, min_periods=30).mean()
        df['ndvi_change'] = df['value'] - df['baseline']
        
        # Detect significant decline
        df['vegetation_loss'] = df['ndvi_change'] < threshold
        
        # Calculate trend (slope over 30-day window)
        def calculate_trend(values):
            if len(values) < 5:
                return 0
            x = np.arange(len(values))
            slope, _, _, _, _ = stats.linregress(x, values)
            return slope
        
        df['trend'] = df['value'].rolling(window=30, min_periods=5).apply(
            calculate_trend, raw=True
        )
        
        # Flag sustained vegetation loss
        df['sustained_loss'] = False
        loss_groups = (df['vegetation_loss'] != df['vegetation_loss'].shift()).cumsum()
        
        for group_id in loss_groups.unique():
            group_mask = loss_groups == group_id
            if df.loc[group_mask, 'vegetation_loss'].any():
                duration = group_mask.sum()
                if duration >= min_duration:
                    df.loc[group_mask, 'sustained_loss'] = True
        
        return df
    
    def seasonal_decomposition(self, timeseries: pd.DataFrame,
                              period: int = 365,
                              model: str = 'additive') -> Dict[str, pd.Series]:
        """
        Decompose time series into trend, seasonal, and residual components.
        
        Args:
            timeseries: DataFrame with 'date' and 'value' columns
            period: Seasonal period (365 for yearly seasonality)
            model: 'additive' or 'multiplicative'
        
        Returns:
            Dictionary with trend, seasonal, residual components
        """
        df = timeseries.copy()
        df = df.sort_values('date').reset_index(drop=True)
        
        # Ensure we have enough data
        if len(df) < 2 * period:
            warnings.warn(f"Data length ({len(df)}) < 2*period ({2*period}). "
                         f"Reducing period to {len(df)//2}")
            period = max(len(df) // 2, 7)
        
        # Fill any missing values for decomposition
        values = fill_missing_values(df['value'])
        
        # Perform decomposition
        try:
            decomposition = seasonal_decompose(
                values,
                model=model,
                period=period,
                extrapolate_trend='freq'
            )
            
            return {
                'trend': pd.Series(decomposition.trend, index=df['date']),
                'seasonal': pd.Series(decomposition.seasonal, index=df['date']),
                'residual': pd.Series(decomposition.resid, index=df['date']),
                'observed': pd.Series(values, index=df['date'])
            }
        except Exception as e:
            warnings.warn(f"Decomposition failed: {e}. Returning original data.")
            return {
                'trend': pd.Series(values, index=df['date']),
                'seasonal': pd.Series(np.zeros(len(values)), index=df['date']),
                'residual': pd.Series(np.zeros(len(values)), index=df['date']),
                'observed': pd.Series(values, index=df['date'])
            }
    
    def detect_heat_islands(self, lst_raster: np.ndarray,
                           threshold_percentile: float = 90) -> np.ndarray:
        """
        Detect urban heat islands in LST raster data.
        
        Args:
            lst_raster: 2D array of land surface temperature
            threshold_percentile: Percentile threshold for hot spots
        
        Returns:
            Binary mask of heat islands
        """
        # Remove NaN values for threshold calculation
        valid_data = lst_raster[~np.isnan(lst_raster)]
        threshold = np.percentile(valid_data, threshold_percentile)
        
        # Create binary mask
        heat_island_mask = lst_raster > threshold
        
        # Apply spatial filtering to remove isolated pixels
        heat_island_mask = gaussian_filter(heat_island_mask.astype(float), sigma=1) > 0.5
        
        return heat_island_mask.astype(int)
    
    def detect_drought_periods(self, rainfall_data: pd.DataFrame,
                              ndvi_data: pd.DataFrame,
                              rainfall_threshold: float = 0.3,
                              ndvi_threshold: float = 0.3) -> pd.DataFrame:
        """
        Detect drought periods using combined rainfall and NDVI indicators.
        
        Args:
            rainfall_data: DataFrame with 'date' and 'value' columns
            ndvi_data: DataFrame with 'date' and 'value' columns
            rainfall_threshold: Percentile threshold for low rainfall (0-1)
            ndvi_threshold: Percentile threshold for low NDVI (0-1)
        
        Returns:
            DataFrame with drought indicators
        """
        # Merge datasets
        rain_df = rainfall_data.copy()
        rain_df['date'] = pd.to_datetime(rain_df['date'])
        rain_df = rain_df.rename(columns={'value': 'rainfall'})
        
        ndvi_df = ndvi_data.copy()
        ndvi_df['date'] = pd.to_datetime(ndvi_df['date'])
        ndvi_df = ndvi_df.rename(columns={'value': 'ndvi'})
        
        df = pd.merge(rain_df, ndvi_df, on='date', how='inner')
        df = df.sort_values('date').reset_index(drop=True)
        
        # Calculate percentile thresholds
        rain_threshold_val = df['rainfall'].quantile(rainfall_threshold)
        ndvi_threshold_val = df['ndvi'].quantile(ndvi_threshold)
        
        # Detect drought conditions
        df['low_rainfall'] = df['rainfall'] < rain_threshold_val
        df['low_ndvi'] = df['ndvi'] < ndvi_threshold_val
        
        # Combined drought indicator
        df['drought'] = df['low_rainfall'] & df['low_ndvi']
        
        # Calculate Standardized Precipitation Index (SPI) - simplified version
        # Rolling 90-day cumulative rainfall
        df['rainfall_90d'] = df['rainfall'].rolling(window=90, min_periods=30).sum()
        rain_mean = df['rainfall_90d'].mean()
        rain_std = df['rainfall_90d'].std()
        df['spi'] = (df['rainfall_90d'] - rain_mean) / rain_std
        
        # Drought severity based on SPI
        df['drought_severity'] = 'None'
        df.loc[df['spi'] < -1, 'drought_severity'] = 'Moderate'
        df.loc[df['spi'] < -1.5, 'drought_severity'] = 'Severe'
        df.loc[df['spi'] < -2, 'drought_severity'] = 'Extreme'
        
        return df
    
    def identify_anomaly_periods(self, data: pd.DataFrame,
                                value_column: str = 'value',
                                method: str = 'zscore',
                                threshold: float = 2.0) -> pd.DataFrame:
        """
        Identify anomaly periods in time series data.
        
        Args:
            data: DataFrame with 'date' and value columns
            value_column: Name of the column to analyze
            method: 'zscore' or 'iqr'
            threshold: Threshold for anomaly detection
        
        Returns:
            DataFrame with anomaly indicators
        """
        df = data.copy()
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        
        values = df[value_column].values
        
        if method == 'zscore':
            # Z-score method
            mean = np.nanmean(values)
            std = np.nanstd(values)
            z_scores = np.abs((values - mean) / std)
            df['is_anomaly'] = z_scores > threshold
            df['anomaly_score'] = z_scores
        
        elif method == 'iqr':
            # Interquartile range method
            q1 = np.nanpercentile(values, 25)
            q3 = np.nanpercentile(values, 75)
            iqr = q3 - q1
            lower_bound = q1 - threshold * iqr
            upper_bound = q3 + threshold * iqr
            df['is_anomaly'] = (values < lower_bound) | (values > upper_bound)
            df['anomaly_score'] = np.where(
                values < lower_bound,
                (lower_bound - values) / iqr,
                np.where(values > upper_bound, (values - upper_bound) / iqr, 0)
            )
        
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return df


# Convenience functions
def preprocess_all_data(data_dict: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """
    Preprocess all loaded satellite data.
    
    Args:
        data_dict: Dictionary with 'ndvi', 'lst', 'rainfall' DataFrames
    
    Returns:
        Dictionary with preprocessed DataFrames
    """
    preprocessor = ClimateDataPreprocessor()
    results = {}
    
    if 'ndvi' in data_dict:
        results['ndvi'] = preprocessor.generate_ndvi_timeseries(data_dict['ndvi'])
        results['vegetation_loss'] = preprocessor.detect_vegetation_loss(data_dict['ndvi'])
    
    if 'lst' in data_dict:
        results['lst'] = preprocessor.compute_temperature_anomalies(data_dict['lst'])
    
    if 'rainfall' in data_dict and 'ndvi' in data_dict:
        results['drought'] = preprocessor.detect_drought_periods(
            data_dict['rainfall'], 
            data_dict['ndvi']
        )
    
    return results
