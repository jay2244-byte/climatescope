"""
Forecasting Module for ClimateScope
Implements Prophet and LSTM models for time series prediction.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, List, Optional
import warnings
import os

# Prophet
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    warnings.warn("Prophet not available. Install with: pip install prophet")

# TensorFlow/Keras for LSTM
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    from sklearn.preprocessing import MinMaxScaler
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    warnings.warn("TensorFlow not available. Install with: pip install tensorflow")

from src.utils import ensure_dir_exists


class ProphetForecaster:
    """
    Facebook Prophet wrapper for climate time series forecasting.
    """
    
    def __init__(self, name: str = "climate_model"):
        """
        Initialize Prophet forecaster.
        
        Args:
            name: Model name for identification
        """
        if not PROPHET_AVAILABLE:
            raise ImportError("Prophet is required. Install with: pip install prophet")
        
        self.name = name
        self.model = None
        self.forecast_df = None
    
    def fit(self, data: pd.DataFrame, 
            seasonality_mode: str = 'multiplicative',
            yearly_seasonality: bool = True,
            weekly_seasonality: bool = False) -> None:
        """
        Train Prophet model on time series data.
        
        Args:
            data: DataFrame with 'date' and 'value' columns
            seasonality_mode: 'additive' or 'multiplicative'
            yearly_seasonality: Include yearly seasonality
            weekly_seasonality: Include weekly seasonality
        """
        # Prepare data in Prophet format (ds, y)
        df = data.copy()
        df = df.rename(columns={'date': 'ds', 'value': 'y'})
        df['ds'] = pd.to_datetime(df['ds'])
        
        # Initialize and train model
        self.model = Prophet(
            seasonality_mode=seasonality_mode,
            yearly_seasonality=yearly_seasonality,
            weekly_seasonality=weekly_seasonality,
            daily_seasonality=False
        )
        
        # Suppress Prophet's verbose output
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model.fit(df)
        
        print(f"✓ Prophet model '{self.name}' trained on {len(df)} samples")
    
    def predict(self, periods: int = 30, freq: str = 'D') -> pd.DataFrame:
        """
        Generate forecasts for future periods.
        
        Args:
            periods: Number of periods to forecast
            freq: Frequency ('D' for daily, 'W' for weekly, 'M' for monthly)
        
        Returns:
            DataFrame with predictions and confidence intervals
        """
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        # Create future dataframe
        future = self.model.make_future_dataframe(periods=periods, freq=freq)
        
        # Generate forecast
        forecast = self.model.predict(future)
        self.forecast_df = forecast
        
        # Return relevant columns
        result = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
        result = result.rename(columns={
            'ds': 'date',
            'yhat': 'forecast',
            'yhat_lower': 'lower_bound',
            'yhat_upper': 'upper_bound'
        })
        
        return result
    
    def detect_anomalies(self, data: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
        """
        Detect anomalies using Prophet's uncertainty intervals.
        
        Args:
            data: DataFrame with 'date' and 'value' columns
            threshold: Confidence threshold (0-1)
        
        Returns:
            DataFrame with anomaly indicators
        """
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        # Prepare data
        df = data.copy()
        df = df.rename(columns={'date': 'ds', 'value': 'y'})
        df['ds'] = pd.to_datetime(df['ds'])
        
        # Get predictions
        forecast = self.model.predict(df)
        
        # Detect anomalies (outside confidence intervals)
        df['forecast'] = forecast['yhat'].values
        df['lower'] = forecast['yhat_lower'].values
        df['upper'] = forecast['yhat_upper'].values
        
        df['is_anomaly'] = (df['y'] < df['lower']) | (df['y'] > df['upper'])
        df['anomaly_score'] = np.where(
            df['y'] < df['lower'],
            (df['lower'] - df['y']) / (df['upper'] - df['lower']),
            np.where(
                df['y'] > df['upper'],
                (df['y'] - df['upper']) / (df['upper'] - df['lower']),
                0
            )
        )
        
        result = df.rename(columns={'ds': 'date', 'y': 'value'})
        return result[['date', 'value', 'forecast', 'is_anomaly', 'anomaly_score']]
    
    def get_components(self) -> Dict[str, pd.DataFrame]:
        """
        Get forecast components (trend, seasonality).
        
        Returns:
            Dictionary with component DataFrames
        """
        if self.forecast_df is None:
            raise ValueError("No forecast available. Call predict() first.")
        
        components = {}
        
        if 'trend' in self.forecast_df.columns:
            components['trend'] = self.forecast_df[['ds', 'trend']].copy()
        
        if 'yearly' in self.forecast_df.columns:
            components['yearly'] = self.forecast_df[['ds', 'yearly']].copy()
        
        if 'weekly' in self.forecast_df.columns:
            components['weekly'] = self.forecast_df[['ds', 'weekly']].copy()
        
        return components


class LSTMForecaster:
    """
    LSTM neural network for multivariate climate time series forecasting.
    """
    
    def __init__(self, name: str = "lstm_model", lookback: int = 30):
        """
        Initialize LSTM forecaster.
        
        Args:
            name: Model name for identification
            lookback: Number of past timesteps to use for prediction
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required. Install with: pip install tensorflow")
        
        self.name = name
        self.lookback = lookback
        self.model = None
        self.scaler = MinMaxScaler()
        self.history = None
    
    def build_model(self, input_shape: Tuple[int, int],
                   layers: List[int] = [64, 32],
                   dropout: float = 0.2) -> None:
        """
        Build LSTM model architecture.
        
        Args:
            input_shape: Tuple of (timesteps, features)
            layers: List of LSTM layer sizes
            dropout: Dropout rate for regularization
        """
        model = Sequential(name=self.name)
        
        # First LSTM layer
        model.add(LSTM(layers[0], return_sequences=len(layers) > 1, 
                      input_shape=input_shape))
        model.add(Dropout(dropout))
        
        # Additional LSTM layers
        for i, units in enumerate(layers[1:], 1):
            return_seq = i < len(layers) - 1
            model.add(LSTM(units, return_sequences=return_seq))
            model.add(Dropout(dropout))
        
        # Output layer
        model.add(Dense(1))
        
        # Compile model
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        self.model = model
        print(f"✓ LSTM model '{self.name}' built")
        print(f"  Architecture: {layers}")
        print(f"  Lookback: {self.lookback} timesteps")
    
    def prepare_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare sequences for LSTM training.
        
        Args:
            data: 1D array of time series values
        
        Returns:
            Tuple of (X, y) arrays
        """
        X, y = [], []
        
        for i in range(len(data) - self.lookback):
            X.append(data[i:i + self.lookback])
            y.append(data[i + self.lookback])
        
        return np.array(X), np.array(y)
    
    def train(self, data: pd.DataFrame,
             epochs: int = 50,
             batch_size: int = 32,
             validation_split: float = 0.2,
             verbose: int = 0) -> None:
        """
        Train LSTM model on time series data.
        
        Args:
            data: DataFrame with 'date' and 'value' columns
            epochs: Number of training epochs
            batch_size: Batch size for training
            validation_split: Fraction of data for validation
            verbose: Verbosity level (0, 1, or 2)
        """
        # Prepare data
        df = data.copy()
        df = df.sort_values('date').reset_index(drop=True)
        values = df['value'].values.reshape(-1, 1)
        
        # Scale data
        scaled_data = self.scaler.fit_transform(values)
        
        # Create sequences
        X, y = self.prepare_sequences(scaled_data.flatten())
        
        # Reshape for LSTM (samples, timesteps, features)
        X = X.reshape(X.shape[0], X.shape[1], 1)
        
        # Build model if not already built
        if self.model is None:
            self.build_model(input_shape=(self.lookback, 1))
        
        # Early stopping callback
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        # Train model
        self.history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stop],
            verbose=verbose
        )
        
        print(f"✓ LSTM model trained on {len(X)} sequences")
        print(f"  Final loss: {self.history.history['loss'][-1]:.4f}")
    
    def forecast(self, data: pd.DataFrame, steps: int = 30) -> pd.DataFrame:
        """
        Generate multi-step forecasts.
        
        Args:
            data: DataFrame with historical 'date' and 'value' columns
            steps: Number of future steps to forecast
        
        Returns:
            DataFrame with forecasts
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Prepare last sequence
        df = data.copy()
        df = df.sort_values('date').reset_index(drop=True)
        values = df['value'].values.reshape(-1, 1)
        scaled_data = self.scaler.transform(values)
        
        # Get last lookback period
        current_sequence = scaled_data[-self.lookback:].flatten()
        
        # Generate forecasts
        predictions = []
        for _ in range(steps):
            # Reshape for prediction
            X = current_sequence.reshape(1, self.lookback, 1)
            
            # Predict next value
            pred_scaled = self.model.predict(X, verbose=0)[0, 0]
            predictions.append(pred_scaled)
            
            # Update sequence (sliding window)
            current_sequence = np.append(current_sequence[1:], pred_scaled)
        
        # Inverse transform predictions
        predictions = np.array(predictions).reshape(-1, 1)
        predictions = self.scaler.inverse_transform(predictions).flatten()
        
        # Create forecast DataFrame
        last_date = df['date'].iloc[-1]
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=steps,
            freq='D'
        )
        
        forecast_df = pd.DataFrame({
            'date': future_dates,
            'forecast': predictions
        })
        
        return forecast_df
    
    def save_model(self, directory: str = "models/saved_models") -> None:
        """
        Save trained model to disk.
        
        Args:
            directory: Directory to save model
        """
        if self.model is None:
            raise ValueError("No model to save.")
        
        ensure_dir_exists(directory)
        model_path = os.path.join(directory, f"{self.name}.h5")
        self.model.save(model_path)
        print(f"✓ Model saved to {model_path}")
    
    def load_model(self, directory: str = "models/saved_models") -> None:
        """
        Load trained model from disk.
        
        Args:
            directory: Directory containing saved model
        """
        model_path = os.path.join(directory, f"{self.name}.h5")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        self.model = load_model(model_path)
        print(f"✓ Model loaded from {model_path}")


def detect_trend_changes(timeseries: pd.DataFrame, 
                        window: int = 30,
                        threshold: float = 0.5) -> pd.DataFrame:
    """
    Detect significant trend changes in time series.
    
    Args:
        timeseries: DataFrame with 'date' and 'value' columns
        window: Window size for trend calculation
        threshold: Threshold for significant change
    
    Returns:
        DataFrame with trend change indicators
    """
    from scipy import stats
    
    df = timeseries.copy()
    df = df.sort_values('date').reset_index(drop=True)
    
    # Calculate rolling trend (slope)
    def calc_slope(values):
        if len(values) < 2:
            return 0
        x = np.arange(len(values))
        slope, _, _, _, _ = stats.linregress(x, values)
        return slope
    
    df['trend'] = df['value'].rolling(window=window, min_periods=5).apply(
        calc_slope, raw=True
    )
    
    # Detect trend changes
    df['trend_change'] = df['trend'].diff().abs()
    df['significant_change'] = df['trend_change'] > threshold
    
    return df
