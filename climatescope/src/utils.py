"""
Utility Functions for ClimateScope
Provides helper functions for date handling, coordinate validation, and data processing.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Tuple, List, Dict, Optional
import os
import json


def validate_date_range(start_date: str, end_date: str) -> Tuple[datetime, datetime]:
    """
    Validate and parse date range strings.
    
    Args:
        start_date: Start date string (YYYY-MM-DD)
        end_date: End date string (YYYY-MM-DD)
    
    Returns:
        Tuple of datetime objects (start, end)
    
    Raises:
        ValueError: If date format is invalid or start > end
    """
    try:
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)
        
        if start >= end:
            raise ValueError("Start date must be before end date")
        
        return start, end
    except Exception as e:
        raise ValueError(f"Invalid date format: {e}")


def validate_coordinates(lat: float, lon: float) -> bool:
    """
    Validate latitude and longitude coordinates.
    
    Args:
        lat: Latitude (-90 to 90)
        lon: Longitude (-180 to 180)
    
    Returns:
        True if valid, False otherwise
    """
    return (-90 <= lat <= 90) and (-180 <= lon <= 180)


def create_bounding_box(center_lat: float, center_lon: float, 
                       size_km: float = 50) -> Dict[str, float]:
    """
    Create a bounding box around a center point.
    
    Args:
        center_lat: Center latitude
        center_lon: Center longitude
        size_km: Size of box in kilometers (default 50km)
    
    Returns:
        Dictionary with min_lat, max_lat, min_lon, max_lon
    """
    # Approximate conversion: 1 degree ≈ 111 km
    degree_offset = size_km / 111.0
    
    return {
        'min_lat': center_lat - degree_offset,
        'max_lat': center_lat + degree_offset,
        'min_lon': center_lon - degree_offset,
        'max_lon': center_lon + degree_offset
    }


def generate_date_range(start_date: str, end_date: str, 
                       freq: str = 'D') -> pd.DatetimeIndex:
    """
    Generate a date range with specified frequency.
    
    Args:
        start_date: Start date string
        end_date: End date string
        freq: Frequency ('D' for daily, 'W' for weekly, 'M' for monthly)
    
    Returns:
        Pandas DatetimeIndex
    """
    return pd.date_range(start=start_date, end=end_date, freq=freq)


def normalize_data(data: np.ndarray, method: str = 'minmax') -> np.ndarray:
    """
    Normalize data using specified method.
    
    Args:
        data: Input array
        method: 'minmax' or 'zscore'
    
    Returns:
        Normalized array
    """
    if method == 'minmax':
        data_min = np.nanmin(data)
        data_max = np.nanmax(data)
        return (data - data_min) / (data_max - data_min) if data_max != data_min else data
    elif method == 'zscore':
        return (data - np.nanmean(data)) / np.nanstd(data)
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def fill_missing_values(data: pd.Series, method: str = 'linear') -> pd.Series:
    """
    Fill missing values in time series data.
    
    Args:
        data: Pandas Series with potential NaN values
        method: Interpolation method ('linear', 'polynomial', 'spline')
    
    Returns:
        Series with filled values
    """
    if method == 'linear':
        return data.interpolate(method='linear', limit_direction='both')
    else:
        return data.interpolate(method=method, limit_direction='both')


def calculate_moving_average(data: pd.Series, window: int = 7) -> pd.Series:
    """
    Calculate moving average for smoothing time series.
    
    Args:
        data: Input time series
        window: Window size for moving average
    
    Returns:
        Smoothed series
    """
    return data.rolling(window=window, center=True, min_periods=1).mean()


def get_color_palette(data_type: str) -> List[str]:
    """
    Get appropriate color palette for different data types.
    
    Args:
        data_type: Type of data ('ndvi', 'lst', 'rainfall', 'anomaly')
    
    Returns:
        List of color hex codes
    """
    palettes = {
        'ndvi': ['#d73027', '#fee08b', '#66bd63', '#1a9850'],  # Red to Green
        'lst': ['#2166ac', '#f7f7f7', '#b2182b'],  # Blue to Red (temperature)
        'rainfall': ['#f7fbff', '#6baed6', '#08519c'],  # Light to dark blue
        'anomaly': ['#d73027', '#ffffbf', '#1a9850']  # Diverging
    }
    return palettes.get(data_type, ['#3182bd', '#9ecae1', '#deebf7'])


def ensure_dir_exists(directory: str) -> None:
    """
    Ensure a directory exists, create if it doesn't.
    
    Args:
        directory: Path to directory
    """
    os.makedirs(directory, exist_ok=True)


def save_json(data: dict, filepath: str) -> None:
    """
    Save dictionary to JSON file.
    
    Args:
        data: Dictionary to save
        filepath: Output file path
    """
    ensure_dir_exists(os.path.dirname(filepath))
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def load_json(filepath: str) -> dict:
    """
    Load dictionary from JSON file.
    
    Args:
        filepath: Input file path
    
    Returns:
        Loaded dictionary
    """
    with open(filepath, 'r') as f:
        return json.load(f)


def calculate_statistics(data: np.ndarray) -> Dict[str, float]:
    """
    Calculate basic statistics for an array.
    
    Args:
        data: Input array
    
    Returns:
        Dictionary with mean, std, min, max, median
    """
    return {
        'mean': float(np.nanmean(data)),
        'std': float(np.nanstd(data)),
        'min': float(np.nanmin(data)),
        'max': float(np.nanmax(data)),
        'median': float(np.nanmedian(data))
    }


def clip_outliers(data: np.ndarray, n_std: float = 3.0) -> np.ndarray:
    """
    Clip outliers beyond n standard deviations.
    
    Args:
        data: Input array
        n_std: Number of standard deviations for clipping
    
    Returns:
        Clipped array
    """
    mean = np.nanmean(data)
    std = np.nanstd(data)
    lower = mean - n_std * std
    upper = mean + n_std * std
    return np.clip(data, lower, upper)


# Predefined regions for dropdown selection
PREDEFINED_REGIONS = {
    'Amazon Rainforest': {
        'lat': -3.4653,
        'lon': -62.2159,
        'bbox': create_bounding_box(-3.4653, -62.2159, 100)
    },
    'Sahara Desert': {
        'lat': 23.4162,
        'lon': 25.6628,
        'bbox': create_bounding_box(23.4162, 25.6628, 100)
    },
    'Indian Subcontinent': {
        'lat': 20.5937,
        'lon': 78.9629,
        'bbox': create_bounding_box(20.5937, 78.9629, 150)
    },
    'Western Europe': {
        'lat': 50.1109,
        'lon': 8.6821,
        'bbox': create_bounding_box(50.1109, 8.6821, 100)
    },
    'California USA': {
        'lat': 36.7783,
        'lon': -119.4179,
        'bbox': create_bounding_box(36.7783, -119.4179, 100)
    }
}
