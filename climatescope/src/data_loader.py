"""
Data Loader Module for ClimateScope
Handles satellite data ingestion from Google Earth Engine API and local files.
Provides unified interface with automatic fallback mechanism.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Optional, Tuple, List
import os
import warnings

# Try to import Google Earth Engine
try:
    import ee
    GEE_AVAILABLE = True
except ImportError:
    GEE_AVAILABLE = False
    warnings.warn("Google Earth Engine API not available. Using local data only.")

# Try to import rasterio for GeoTIFF handling
try:
    import rasterio
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False
    warnings.warn("Rasterio not available. GeoTIFF support limited.")

from src.utils import validate_date_range, create_bounding_box, ensure_dir_exists


class SatelliteDataLoader:
    """
    Unified satellite data loader with GEE API and local file fallback.
    """
    
    def __init__(self, cache_dir: str = "data/cache", local_data_dir: str = "data/samples"):
        """
        Initialize the data loader.
        
        Args:
            cache_dir: Directory for caching processed data
            local_data_dir: Directory containing local GeoTIFF/CSV files
        """
        self.cache_dir = cache_dir
        self.local_data_dir = local_data_dir
        self.gee_initialized = False
        
        ensure_dir_exists(cache_dir)
        ensure_dir_exists(local_data_dir)
        
        # Try to initialize GEE
        if GEE_AVAILABLE:
            try:
                ee.Initialize()
                self.gee_initialized = True
                print("✓ Google Earth Engine initialized successfully")
            except Exception as e:
                print(f"✗ GEE initialization failed: {e}")
                print("  Falling back to local data sources")
    
    def load_satellite_data(self, 
                          region: str,
                          start_date: str,
                          end_date: str,
                          data_types: List[str] = ['ndvi', 'lst', 'rainfall']) -> Dict[str, pd.DataFrame]:
        """
        Load satellite data for specified region and date range.
        
        Args:
            region: Region name (must be in PREDEFINED_REGIONS)
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            data_types: List of data types to load
        
        Returns:
            Dictionary mapping data type to DataFrame
        """
        print(f"\n📡 Loading satellite data for {region}")
        print(f"   Period: {start_date} to {end_date}")
        print(f"   Data types: {', '.join(data_types)}")
        
        # Validate dates
        start_dt, end_dt = validate_date_range(start_date, end_date)
        
        # Load data
        results = {}
        for data_type in data_types:
            print(f"\n   Loading {data_type.upper()}...")
            
            # Try GEE first, then fall back to local
            if self.gee_initialized:
                try:
                    data = self._load_from_gee(region, start_date, end_date, data_type)
                    print(f"   ✓ Loaded from Google Earth Engine")
                except Exception as e:
                    print(f"   ✗ GEE loading failed: {e}")
                    print(f"   → Falling back to local data")
                    data = self._load_from_local(region, start_date, end_date, data_type)
            else:
                data = self._load_from_local(region, start_date, end_date, data_type)
            
            results[data_type] = data
            print(f"   ✓ Loaded {len(data)} records")
        
        # Cache the results
        self._cache_data(results, region, start_date, end_date)
        
        return results
    
    def _load_from_gee(self, region: str, start_date: str, 
                       end_date: str, data_type: str) -> pd.DataFrame:
        """
        Load data from Google Earth Engine API.
        
        Args:
            region: Region name
            start_date: Start date
            end_date: End date
            data_type: Type of data ('ndvi', 'lst', 'rainfall')
        
        Returns:
            DataFrame with date and value columns
        """
        from src.utils import PREDEFINED_REGIONS
        
        if region not in PREDEFINED_REGIONS:
            raise ValueError(f"Unknown region: {region}")
        
        bbox = PREDEFINED_REGIONS[region]['bbox']
        geometry = ee.Geometry.Rectangle([
            bbox['min_lon'], bbox['min_lat'],
            bbox['max_lon'], bbox['max_lat']
        ])
        
        # Select appropriate dataset
        if data_type == 'ndvi':
            # MODIS NDVI (MOD13A2)
            collection = ee.ImageCollection('MODIS/006/MOD13A2') \
                .filterDate(start_date, end_date) \
                .filterBounds(geometry) \
                .select('NDVI')
            scale_factor = 0.0001
        
        elif data_type == 'lst':
            # MODIS Land Surface Temperature (MOD11A2)
            collection = ee.ImageCollection('MODIS/006/MOD11A2') \
                .filterDate(start_date, end_date) \
                .filterBounds(geometry) \
                .select('LST_Day_1km')
            scale_factor = 0.02  # Kelvin scale
        
        elif data_type == 'rainfall':
            # CHIRPS Rainfall
            collection = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY') \
                .filterDate(start_date, end_date) \
                .filterBounds(geometry) \
                .select('precipitation')
            scale_factor = 1.0
        
        else:
            raise ValueError(f"Unknown data type: {data_type}")
        
        # Extract time series
        def extract_value(image):
            stats = image.reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=geometry,
                scale=1000
            )
            return ee.Feature(None, {
                'date': image.date().format('YYYY-MM-dd'),
                'value': stats.values().get(0)
            })
        
        features = collection.map(extract_value).getInfo()
        
        # Convert to DataFrame
        dates = [f['properties']['date'] for f in features['features']]
        values = [f['properties']['value'] for f in features['features']]
        
        df = pd.DataFrame({
            'date': pd.to_datetime(dates),
            'value': np.array(values) * scale_factor
        })
        
        return df.sort_values('date').reset_index(drop=True)
    
    def _load_from_local(self, region: str, start_date: str,
                        end_date: str, data_type: str) -> pd.DataFrame:
        """
        Load data from local CSV or GeoTIFF files.
        
        Args:
            region: Region name
            start_date: Start date
            end_date: End date
            data_type: Type of data
        
        Returns:
            DataFrame with date and value columns
        """
        # Clean region name for filename
        region_clean = region.lower().replace(' ', '_')
        
        # Try to load CSV file
        csv_path = os.path.join(
            self.local_data_dir,
            f"{region_clean}_{data_type}.csv"
        )
        
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            df['date'] = pd.to_datetime(df['date'])
            
            # Filter by date range
            mask = (df['date'] >= start_date) & (df['date'] <= end_date)
            return df[mask].reset_index(drop=True)
        
        else:
            raise FileNotFoundError(
                f"Local data file not found: {csv_path}\n"
                f"Please generate sample data first using: python sample_data_generator.py"
            )
    
    def _cache_data(self, data: Dict[str, pd.DataFrame], 
                   region: str, start_date: str, end_date: str) -> None:
        """
        Cache loaded data to disk.
        
        Args:
            data: Dictionary of DataFrames
            region: Region name
            start_date: Start date
            end_date: End date
        """
        region_clean = region.lower().replace(' ', '_')
        start_clean = start_date.replace('-', '')
        end_clean = end_date.replace('-', '')
        
        for data_type, df in data.items():
            cache_filename = f"{region_clean}_{data_type}_{start_clean}_{end_clean}.csv"
            cache_path = os.path.join(self.cache_dir, cache_filename)
            df.to_csv(cache_path, index=False)
    
    def load_cached_data(self, region: str, start_date: str,
                        end_date: str, data_type: str) -> Optional[pd.DataFrame]:
        """
        Load data from cache if available.
        
        Args:
            region: Region name
            start_date: Start date
            end_date: End date
            data_type: Type of data
        
        Returns:
            DataFrame if cached, None otherwise
        """
        region_clean = region.lower().replace(' ', '_')
        start_clean = start_date.replace('-', '')
        end_clean = end_date.replace('-', '')
        
        cache_filename = f"{region_clean}_{data_type}_{start_clean}_{end_clean}.csv"
        cache_path = os.path.join(self.cache_dir, cache_filename)
        
        if os.path.exists(cache_path):
            df = pd.read_csv(cache_path)
            df['date'] = pd.to_datetime(df['date'])
            return df
        
        return None


# Convenience function
def load_data(region: str, start_date: str, end_date: str,
              data_types: List[str] = ['ndvi', 'lst', 'rainfall']) -> Dict[str, pd.DataFrame]:
    """
    Convenience function to load satellite data.
    
    Args:
        region: Region name
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        data_types: List of data types to load
    
    Returns:
        Dictionary mapping data type to DataFrame
    """
    loader = SatelliteDataLoader()
    return loader.load_satellite_data(region, start_date, end_date, data_types)
