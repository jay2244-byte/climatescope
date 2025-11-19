"""
Sample Data Generator for ClimateScope
Generates realistic satellite data for testing and demonstration.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Tuple, Optional, Dict
import os

from src.utils import ensure_dir_exists, PREDEFINED_REGIONS


class SatelliteDataGenerator:
    """
    Generate realistic satellite data patterns for climate analytics.
    """
    
    def __init__(self, random_seed: int = 42):
        """
        Initialize the data generator.
        
        Args:
            random_seed: Random seed for reproducibility
        """
        np.random.seed(random_seed)
        self.seasonal_patterns = {
            'tropical': {'amplitude': 0.15, 'offset': 0.7},
            'temperate': {'amplitude': 0.25, 'offset': 0.6},
            'arid': {'amplitude': 0.10, 'offset': 0.3}
        }
    
    def generate_ndvi_timeseries(self,
                                start_date: str,
                                end_date: str,
                                region_type: str = 'temperate',
                                add_noise: bool = True,
                                drought_periods: Optional[list] = None) -> pd.DataFrame:
        """
        Generate realistic NDVI time series.
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            region_type: 'tropical', 'temperate', or 'arid'
            add_noise: Add realistic noise
            drought_periods: List of (start, end) tuples for drought simulation
        
        Returns:
            DataFrame with date and NDVI values
        """
        # Create date range
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        n_days = len(dates)
        
        # Get seasonal parameters
        params = self.seasonal_patterns.get(region_type, self.seasonal_patterns['temperate'])
        
        # Generate base seasonal pattern
        t = np.arange(n_days)
        seasonal = params['amplitude'] * np.sin(2 * np.pi * t / 365.25)
        
        # Add long-term trend (slight increase)
        trend = 0.00005 * t
        
        # Combine components
        ndvi = params['offset'] + seasonal + trend
        
        # Add realistic noise
        if add_noise:
            noise = np.random.normal(0, 0.03, n_days)
            ndvi += noise
        
        # Simulate drought periods if specified
        if drought_periods:
            for drought_start, drought_end in drought_periods:
                drought_mask = (dates >= drought_start) & (dates <= drought_end)
                # Reduce NDVI during drought with gradual decline/recovery
                drought_indices = np.where(drought_mask)[0]
                if len(drought_indices) > 0:
                    mid_idx = len(drought_indices) // 2
                    for i, idx in enumerate(drought_indices):
                        # Create gradual decline and recovery
                        distance_from_mid = abs(i - mid_idx) / mid_idx if mid_idx > 0 else 0
                        reduction = 0.2 * (1 - distance_from_mid)
                        ndvi[idx] -= reduction
        
        # Clip to valid NDVI range
        ndvi = np.clip(ndvi, -0.1, 1.0)
        
        # Create DataFrame
        df = pd.DataFrame({
            'date': dates,
            'value': ndvi
        })
        
        return df
    
    def generate_lst_data(self,
                         start_date: str,
                         end_date: str,
                         baseline_temp: float = 25.0,
                         region_type: str = 'temperate',
                         add_anomalies: bool = True) -> pd.DataFrame:
        """
        Generate realistic Land Surface Temperature data.
        
        Args:
            start_date: Start date
            end_date: End date
            baseline_temp: Average temperature in Celsius
            region_type: Climate type
            add_anomalies: Add heat wave anomalies
        
        Returns:
            DataFrame with date and temperature values
        """
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        n_days = len(dates)
        
        # Temperature parameters by region
        temp_ranges = {
            'tropical': {'amplitude': 3, 'base': 28},
            'temperate': {'amplitude': 12, 'base': 15},
            'arid': {'amplitude': 15, 'base': 30}
        }
        
        params = temp_ranges.get(region_type, temp_ranges['temperate'])
        
        # Generate seasonal temperature pattern
        t = np.arange(n_days)
        seasonal = params['amplitude'] * np.sin(2 * np.pi * t / 365.25 - np.pi/2)
        
        # Add long-term warming trend
        warming_trend = 0.0001 * t  # Gradual warming
        
        # Daily variation
        daily_variation = np.random.normal(0, 1.5, n_days)
        
        # Combine components
        temperature = params['base'] + seasonal + warming_trend + daily_variation
        
        # Add heat wave anomalies
        if add_anomalies:
            # Random heat waves (few per year)
            n_heat_waves = int(n_days / 365 * 2)  # ~2 per year
            for _ in range(n_heat_waves):
                start_idx = np.random.randint(0, n_days - 14)
                duration = np.random.randint(7, 21)  # 1-3 weeks
                end_idx = min(start_idx + duration, n_days)
                
                # Create heat wave pattern (gradual build-up and decline)
                heat_wave = np.zeros(duration)
                mid = duration // 2
                for i in range(duration):
                    dist = abs(i - mid) / mid if mid > 0 else 0
                    heat_wave[i] = 8 * (1 - dist)  # Up to +8°C
                
                temperature[start_idx:end_idx] += heat_wave[:end_idx-start_idx]
        
        df = pd.DataFrame({
            'date': dates,
            'value': temperature
        })
        
        return df
    
    def generate_rainfall_data(self,
                              start_date: str,
                              end_date: str,
                              climate_type: str = 'temperate',
                              add_droughts: bool = True) -> pd.DataFrame:
        """
        Generate realistic rainfall data.
        
        Args:
            start_date: Start date
            end_date: End date
            climate_type: 'tropical', 'temperate', or 'arid'
            add_droughts: Add drought periods
        
        Returns:
            DataFrame with date and rainfall values (mm)
        """
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        n_days = len(dates)
        
        # Rainfall parameters
        rain_params = {
            'tropical': {'mean': 8, 'wet_season': 0.6, 'amplitude': 5},
            'temperate': {'mean': 3, 'wet_season': 0.5, 'amplitude': 2},
            'arid': {'mean': 0.5, 'wet_season': 0.3, 'amplitude': 0.3}
        }
        
        params = rain_params.get(climate_type, rain_params['temperate'])
        
        # Seasonal pattern
        t = np.arange(n_days)
        seasonal = params['amplitude'] * np.sin(2 * np.pi * t / 365.25)
        
        # Base rainfall probability
        base_prob = params['wet_season']
        
        # Generate daily rainfall
        rainfall = np.zeros(n_days)
        for i in range(n_days):
            # Probability of rain varies with season
            rain_prob = base_prob + 0.2 * seasonal[i] / params['amplitude']
            rain_prob = np.clip(rain_prob, 0, 0.9)
            
            if np.random.random() < rain_prob:
                # Rainfall amount (exponential distribution)
                rainfall[i] = np.random.exponential(params['mean'])
        
        # Add drought periods
        if add_droughts:
            n_droughts = int(n_days / 365 * 1.5)  # ~1-2 per year
            for _ in range(n_droughts):
                start_idx = np.random.randint(0, n_days - 60)
                duration = np.random.randint(30, 90)  # 1-3 months
                end_idx = min(start_idx + duration, n_days)
                
                # Reduce rainfall during drought
                rainfall[start_idx:end_idx] *= 0.2
        
        df = pd.DataFrame({
            'date': dates,
            'value': rainfall
        })
        
        return df
    
    def generate_elevation_data(self,
                               region_type: str = 'temperate',
                               size: Tuple[int, int] = (100, 100)) -> np.ndarray:
        """
        Generate elevation/terrain data (simplified LiDAR alternative).
        
        Args:
            region_type: Climate type
            size: Raster size (height, width)
        
        Returns:
            2D array of elevation values
        """
        # Create base elevation using Perlin-like noise
        x = np.linspace(0, 10, size[0])
        y = np.linspace(0, 10, size[1])
        X, Y = np.meshgrid(x, y)
        
        # Multiple frequency components for realistic terrain
        elevation = (
            100 * np.sin(X) * np.cos(Y) +
            50 * np.sin(2*X) * np.cos(2*Y) +
            25 * np.sin(4*X) * np.cos(4*Y)
        )
        
        # Add random noise
        elevation += np.random.normal(0, 10, size)
        
        # Adjust baseline by region
        if region_type == 'tropical':
            elevation += 200  # Lower elevation
        elif region_type == 'temperate':
            elevation += 500
        elif region_type == 'arid':
            elevation += 800  # Higher elevation
        
        return elevation
    
    def export_to_csv(self, data: pd.DataFrame, filename: str, 
                     directory: str = "data/samples") -> str:
        """
        Export time series data to CSV.
        
        Args:
            data: DataFrame to export
            filename: Output filename
            directory: Output directory
        
        Returns:
            Full path to saved file
        """
        ensure_dir_exists(directory)
        filepath = os.path.join(directory, filename)
        data.to_csv(filepath, index=False)
        return filepath
    
    def generate_complete_dataset(self,
                                 region_name: str,
                                 start_date: str,
                                 end_date: str,
                                 region_type: str = 'temperate') -> Dict[str, pd.DataFrame]:
        """
        Generate complete dataset for a region.
        
        Args:
            region_name: Name of the region
            start_date: Start date
            end_date: End date
            region_type: Climate type
        
        Returns:
            Dictionary with all generated datasets
        """
        print(f"\n🌍 Generating sample data for {region_name}")
        print(f"   Period: {start_date} to {end_date}")
        print(f"   Climate type: {region_type}")
        
        # Determine drought periods (1-2 per dataset)
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)
        n_days = (end - start).days
        
        drought_periods = []
        if n_days > 180:
            # Add a drought period
            drought_start = start + pd.Timedelta(days=np.random.randint(60, n_days-120))
            drought_end = drought_start + pd.Timedelta(days=np.random.randint(30, 60))
            drought_periods.append((drought_start, drought_end))
            print(f"   📉 Simulating drought: {drought_start.date()} to {drought_end.date()}")
        
        # Generate all data types
        datasets = {}
        
        print("\n   Generating NDVI data...")
        datasets['ndvi'] = self.generate_ndvi_timeseries(
            start_date, end_date, region_type, add_noise=True,
            drought_periods=drought_periods
        )
        
        print("   Generating LST data...")
        datasets['lst'] = self.generate_lst_data(
            start_date, end_date, region_type=region_type, add_anomalies=True
        )
        
        print("   Generating Rainfall data...")
        datasets['rainfall'] = self.generate_rainfall_data(
            start_date, end_date, climate_type=region_type, add_droughts=True
        )
        
        # Export to CSV
        region_clean = region_name.lower().replace(' ', '_')
        for data_type, data in datasets.items():
            filename = f"{region_clean}_{data_type}.csv"
            filepath = self.export_to_csv(data, filename)
            print(f"   ✓ Saved {filename}")
        
        print(f"\n✅ Complete dataset generated for {region_name}")
        
        return datasets


def generate_all_sample_data():
    """
    Generate sample data for all predefined regions.
    """
    generator = SatelliteDataGenerator()
    
    # Date range for generation (2 years of data)
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=730)).strftime('%Y-%m-%d')
    
    # Climate types for each region
    region_climate = {
        'Amazon Rainforest': 'tropical',
        'Sahara Desert': 'arid',
        'Indian Subcontinent': 'tropical',
        'Western Europe': 'temperate',
        'California USA': 'temperate'
    }
    
    print("=" * 70)
    print("ClimateScope - Sample Data Generation")
    print("=" * 70)
    
    for region_name in PREDEFINED_REGIONS.keys():
        climate_type = region_climate.get(region_name, 'temperate')
        generator.generate_complete_dataset(
            region_name, start_date, end_date, climate_type
        )
    
    print("\n" + "=" * 70)
    print("✅ All sample data generated successfully!")
    print("=" * 70)
    print("\nSample files saved to: data/samples/")
    print("You can now run the ClimateScope dashboard:")
    print("  streamlit run dashboard.py")
    print("=" * 70)


if __name__ == "__main__":
    generate_all_sample_data()
