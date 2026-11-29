#!/usr/bin/env python3
"""
HRRR Model vs Buoy Observation Comparison - MULTI-BUOY VERSION
Compares NOAA buoy wind observations to HRRR model forecasts
MODIFIED: Uses data from 2015 onwards, processes multiple buoys

This script demonstrates how to:
1. Load buoy observation data from your analysis (2020+)
2. Resample buoy data from 10-min intervals to hourly averages
3. Apply height correction to match HRRR model height (10m)
4. Download corresponding HRRR model data (hourly)
5. Extract model forecasts at buoy locations
6. Compare and visualize differences for multiple buoys

HEIGHT CORRECTION:
- Buoy anemometer heights are configurable (typically 5m for NDBC buoys)
- HRRR model winds are at 10m above ground level
- Three correction methods available:
  * 'hybrid' (RECOMMENDED): Logarithmic for light winds, power law for strong winds
  * 'power_law': Simple power law with exponent 0.11
  * 'logarithmic': Full logarithmic profile with neutral stability assumption
  * 'none': No correction applied

NOTE: Buoy observations are averaged to hourly intervals to match the 
temporal resolution of HRRR forecasts. This provides a more statistically 
valid comparison than matching high-frequency observations to hourly forecasts.

REQUIREMENTS:
pip install herbie-data pandas matplotlib seaborn numpy scipy

For local monthly HRRR files (recommended):
pip install pygrib

HRRR Info:
- High-Resolution Rapid Refresh model
- 3 km horizontal resolution
- Hourly forecasts
- "Analysis time" (F00) = nowcast/time-zero
- Available from 2014-present
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from datetime import datetime, timedelta
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import warnings

# Try to import herbie (for HRRR data access)
try:
    from herbie import Herbie
    HERBIE_AVAILABLE = True
except ImportError:
    print("⚠️  Warning: herbie-data not installed")
    print("Install with: pip install herbie-data")
    HERBIE_AVAILABLE = False

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 12)

# ============================================================
# BUOY CONFIGURATION - ADD/REMOVE BUOYS HERE
# ============================================================
# Define which buoys to process
# Set a buoy to True to process it, False to skip it
BUOYS_TO_PROCESS = {
    'SRLM4': True,    # Spectacle Reef
    '45003': True,    # North Lake Huron
    '45008': True,    # South Lake Huron
    'C45149': True,   # Southern Lake Huron (Canadian)
    '45209': True,    # Lakeport
}

# Buoy locations (lat, lon) - add new buoys here as data becomes available
BUOY_LOCATIONS = {
    'SRLM4': (45.87, -84.60),   # Spectacle Reef
    '45003': (45.35, -82.85),    # North Lake Huron
    '45008': (44.28, -82.42),    # South Lake Huron
    'C45149': (43.63, -82.40),   # Southern Lake Huron (Canadian)
    '45209': (42.99, -82.50),    # Lakeport
}

# Buoy names for plotting
BUOY_NAMES = {
    'SRLM4': 'Spectacle Reef',
    '45003': 'North Lake Huron',
    '45008': 'South Lake Huron',
    'C45149': 'Southern Lake Huron (Canadian)',
    '45209': 'Lakeport',
}

# ============================================================
# ANEMOMETER HEIGHT CONFIGURATION
# ============================================================
# Anemometer heights (meters above sea level)
# Source: NDBC station pages - https://www.ndbc.noaa.gov/station_page.php?station=XXXXX
# Standard NDBC buoys typically have anemometers at 5.0m
# Update these values with actual heights from NDBC metadata for better accuracy
ANEMOMETER_HEIGHTS = {
    'SRLM4': 30.0,   # Spectacle Reef - verify from NDBC
    '45003': 3.6,    # North Lake Huron - standard NDBC height
    '45008': 3.6,    # South Lake Huron - standard NDBC height
    'C45149': 5.0,   # Southern Lake Huron (Canadian)
    '45209': 3.0,    # Lakeport - standard NDBC height
}

# HRRR model wind height (standard for all HRRR output)
HRRR_HEIGHT = 10.0  # meters above ground level

# Wind speed height correction method
# Options: 'hybrid' (recommended), 'power_law', 'logarithmic', 'none'
HEIGHT_CORRECTION_METHOD = 'none'  # Buoy data now normalized to 10m, no correction needed

# ============================================================
# LOCAL HRRR FILES CONFIGURATION
# ============================================================
# Set this to the directory containing your HRRR GRIB files
LOCAL_HRRR_DIR = os.path.expanduser('~/Claude/data/HRRR')

# Set to True to use local files, False to download
USE_LOCAL_FILES = True

# File naming pattern - these are MONTHLY aggregated files
# Pattern: hrrr_YYYY_MM.grib2 (contains all hours for that month)
FILE_NAME_PATTERN = 'hrrr_{YYYY}_{MM}.grib2'

# Subdirectory structure (no subdirectories in this case)
SUBDIR_PATTERN = ''

# Flag to indicate these are monthly files (not hourly)
MONTHLY_FILES = True

# Number of parallel workers for processing (set to 1 to disable)
# Good starting point: 4-8 for I/O-bound tasks like reading GRIB files
NUM_WORKERS = 8
# ============================================================

# Date filter - use data from 2015 onwards
START_DATE = '2015-01-01'

# Suppress annoying warnings
warnings.filterwarnings('ignore', message='.*Ignoring.*index file.*')
warnings.filterwarnings('ignore', category=FutureWarning)

# The HRRR CONUS grid is Lambert conformal, and its U and V follow the grid axes,
# not true east and north. Grid north equals true north only on the orientation longitude.
HRRR_ORIENTATION_LON = -97.5
HRRR_TANGENT_LAT = 38.5

def grid_rotation_deg(lon):
    """
    Degrees that HRRR grid north points clockwise (east) of true north.

    Args:
        lon: longitude of the grid point (-180..180 or 0..360)
    """
    lon = (lon + 180.0) % 360.0 - 180.0
    return (lon - HRRR_ORIENTATION_LON) * np.sin(np.radians(HRRR_TANGENT_LAT))

def model_wind(u10, v10, lon):
    """
    Wind speed and true direction from HRRR 10 m wind components.

    Args:
        u10, v10: grid-relative components as stored in the HRRR GRIB2 file (m/s)
        lon: longitude of the grid point (-180..180 or 0..360)

    Returns:
        tuple: (speed in m/s, direction the wind blows from in degrees true)
    """
    speed = np.sqrt(u10**2 + v10**2)
    grid_direction = 270 - np.degrees(np.arctan2(v10, u10))
    return speed, (grid_direction + grid_rotation_deg(lon)) % 360

def select_hour(ds, when):
    """
    The part of a HRRR dataset valid at exactly `when`, or None if that hour is not in it.

    A neighbouring hour is never substituted: the archive has gaps, and comparing an
    observation with another hour's model wind would distort the error statistics.
    """
    time_var = 'time' if 'time' in ds.dims or 'time' in ds.coords else 'valid_time'
    when = pd.Timestamp(when)
    if ds[time_var].ndim == 0:  # a file holding a single hour has nothing to select from
        return ds if pd.Timestamp(ds[time_var].values) == when else None
    try:
        return ds.sel({time_var: when})
    except KeyError:
        return None

def load_buoy_observations(csv_file, station_id):
    """
    Load buoy observation data from your analysis CSV
    Filters to 2020 and later for HRRR comparison
    Resamples to hourly averages to match HRRR temporal resolution
    
    Returns:
        DataFrame with hourly datetime index
    """
    print(f"Loading buoy observations for {station_id}...")
    
    try:
        df = pd.read_csv(csv_file, index_col=0, parse_dates=True)
        
        # Filter to 2020 and later
        df = df[df.index >= START_DATE]
        
        if len(df) == 0:
            print(f"  ⚠️  No data found from {START_DATE} onwards")
            return None
        
        original_count = len(df)
        
        # Ensure we have wind speed column (in knots from your analysis)
        wind_cols = [c for c in df.columns if 'WSPD' in c.upper() or 'wind' in c.lower()]
        
        if not wind_cols:
            print(f"  ⚠️  No wind speed column found")
            return None
        
        wspd_col = wind_cols[0]
        
        # Create standardized DataFrame WITH datetime index preserved
        obs_df = pd.DataFrame({
            'obs_wspd_kts': df[wspd_col],
        }, index=df.index)
        
        # Add direction if available (will need circular mean for resampling)
        wdir_cols = [c for c in df.columns if 'WDIR' in c.upper() or 'wind_dir' in c.lower()]
        has_wdir_data = False
        if wdir_cols:
            obs_df['obs_wdir_deg'] = df[wdir_cols[0]]
            # Check if we have valid wind direction data
            valid_wdir_count = obs_df['obs_wdir_deg'].notna().sum()
            if valid_wdir_count > 0:
                has_wdir_data = True
                print(f"  Found wind direction data: {valid_wdir_count} valid observations")
            else:
                print(f"  ⚠️  Wind direction column found but contains no valid data")
        else:
            print(f"  ⚠️  No wind direction column found in data")
        
        # Resample to hourly averages to match HRRR temporal resolution
        print(f"  Original data: {original_count} observations at 10-min intervals")
        print(f"  Resampling to hourly averages...")
        
        # For wind speed, use simple mean
        resampled = obs_df[['obs_wspd_kts']].resample('1h').mean()
        
        # For wind direction, use circular mean if available
        if has_wdir_data and 'obs_wdir_deg' in obs_df.columns:
            # Convert to radians, calculate mean of sin and cos, convert back
            obs_df['wdir_rad'] = np.radians(obs_df['obs_wdir_deg'])
            obs_df['sin_wdir'] = np.sin(obs_df['wdir_rad'])
            obs_df['cos_wdir'] = np.cos(obs_df['wdir_rad'])
            
            # Resample sin and cos components
            sin_mean = obs_df['sin_wdir'].resample('1h').mean()
            cos_mean = obs_df['cos_wdir'].resample('1h').mean()
            
            # Calculate circular mean direction
            wdir_mean = np.degrees(np.arctan2(sin_mean, cos_mean)) % 360
            resampled['obs_wdir_deg'] = wdir_mean
            print(f"  Wind direction resampled using circular mean")
        
        # Remove any hours with no data (NaN)
        resampled = resampled.dropna(subset=['obs_wspd_kts'])
        
        if len(resampled) == 0:
            print(f"  ⚠️  No valid hourly averages after resampling")
            return None
        
        print(f"  ✓ Created {len(resampled)} hourly averages from {START_DATE} onwards")
        print(f"  Date range: {resampled.index.min()} to {resampled.index.max()}")
        
        return resampled
        
    except Exception as e:
        print(f"  ✗ Error loading file: {e}")
        return None

def correct_wind_speed_power_law(wind_speed, z1, z2, alpha=0.11):
    """
    Correct wind speed from height z1 to z2 using power law.
    
    Power Law: V2 = V1 * (z2/z1)^alpha
    
    Args:
        wind_speed: Wind speed at height z1 (any units)
        z1: Measurement height (meters)
        z2: Target height (meters)
        alpha: Power law exponent (typically 0.11 for open water)
    
    Returns:
        Wind speed at height z2 (same units as input)
    """
    if z1 == z2:
        return wind_speed
    return wind_speed * (z2 / z1) ** alpha

def correct_wind_speed_logarithmic(wind_speed, z1, z2, z0=0.0002):
    """
    Correct wind speed from height z1 to z2 using logarithmic profile.
    
    Assumes neutral atmospheric stability over open water.
    Logarithmic Profile: V2 = V1 * ln(z2/z0) / ln(z1/z0)
    
    Args:
        wind_speed: Wind speed at height z1 (any units)
        z1: Measurement height (meters)
        z2: Target height (meters)
        z0: Roughness length (meters, default 0.0002 for open water)
    
    Returns:
        Wind speed at height z2 (same units as input)
    """
    if z1 == z2:
        return wind_speed
    return wind_speed * np.log(z2 / z0) / np.log(z1 / z0)

def correct_wind_speed_hybrid(wind_speed, z1, z2):
    """
    Hybrid wind speed correction method (RECOMMENDED).
    
    Uses logarithmic profile for light winds (< 5 m/s) where stability matters most,
    and power law for stronger winds where near-neutral conditions are typical.
    
    Args:
        wind_speed: Wind speed at height z1 (any units - m/s or knots)
        z1: Measurement height (meters)
        z2: Target height (meters)
    
    Returns:
        Wind speed at height z2 (same units as input)
    """
    if z1 == z2:
        return wind_speed
    
    # Threshold in m/s - need to handle both m/s and knots input
    threshold_ms = 5.0    # 5 m/s
    threshold_kts = 9.72   # 5 m/s in knots
    
    # Detect if input is likely in knots (typical range check)
    # Wind speeds in knots are typically ~2x those in m/s
    if np.isscalar(wind_speed):
        # Single value
        likely_knots = wind_speed > 30  # unlikely to have 30 m/s often, likely knots
        threshold = threshold_kts if likely_knots else threshold_ms
        
        if wind_speed < threshold:
            return correct_wind_speed_logarithmic(wind_speed, z1, z2)
        else:
            return correct_wind_speed_power_law(wind_speed, z1, z2)
    else:
        # Array of values - check max to detect units
        max_speed = np.nanmax(wind_speed)
        likely_knots = max_speed > 30  # if max > 30, likely in knots
        threshold = threshold_kts if likely_knots else threshold_ms
        
        # Use logarithmic for light winds, power law for stronger winds
        corrected = np.where(
            wind_speed < threshold,
            correct_wind_speed_logarithmic(wind_speed, z1, z2),
            correct_wind_speed_power_law(wind_speed, z1, z2)
        )
        
        return corrected

def apply_height_correction(obs_df, station_id, method='hybrid'):
    """
    Apply height correction to buoy observations to match HRRR height.
    
    Args:
        obs_df: DataFrame with 'obs_wspd_kts' column
        station_id: Buoy station ID
        method: 'hybrid', 'power_law', 'logarithmic', or 'none'
    
    Returns:
        DataFrame with corrected wind speeds and metadata
    """
    if method == 'none':
        print(f"  No height correction applied")
        obs_df['obs_wspd_corrected_kts'] = obs_df['obs_wspd_kts']
        obs_df['correction_factor'] = 1.0
        return obs_df
    
    # Get heights
    buoy_height = ANEMOMETER_HEIGHTS.get(station_id, 5.0)
    hrrr_height = HRRR_HEIGHT
    
    print(f"  Applying height correction: {buoy_height}m → {hrrr_height}m")
    print(f"  Method: {method}")
    
    # Apply correction
    if method == 'hybrid':
        corrected = correct_wind_speed_hybrid(obs_df['obs_wspd_kts'].values, 
                                              buoy_height, hrrr_height)
    elif method == 'power_law':
        corrected = correct_wind_speed_power_law(obs_df['obs_wspd_kts'].values,
                                                 buoy_height, hrrr_height)
    elif method == 'logarithmic':
        corrected = correct_wind_speed_logarithmic(obs_df['obs_wspd_kts'].values,
                                                   buoy_height, hrrr_height)
    else:
        raise ValueError(f"Unknown correction method: {method}")
    
    obs_df['obs_wspd_corrected_kts'] = corrected
    obs_df['correction_factor'] = corrected / obs_df['obs_wspd_kts']
    
    # Calculate statistics
    mean_correction = obs_df['correction_factor'].mean()
    correction_range = (obs_df['correction_factor'].min(), 
                       obs_df['correction_factor'].max())
    
    print(f"  Mean correction factor: {mean_correction:.4f} ({(mean_correction-1)*100:.2f}% increase)")
    print(f"  Correction range: {correction_range[0]:.4f} to {correction_range[1]:.4f}")
    
    return obs_df

def download_hrrr_data(date, lat, lon, variable='WIND', verbose=False):
    """
    Load HRRR model data from local files or download if needed
    Handles both hourly and monthly aggregated files
    
    Args:
        date: datetime object
        lat: latitude
        lon: longitude  
        variable: HRRR variable to extract
        verbose: if True, print detailed debug info
    
    Returns:
        Dict with model data or None if failed
    """
    
    try:
        import warnings
        # Suppress all annoying warnings
        warnings.filterwarnings('ignore', category=FutureWarning)
        warnings.filterwarnings('ignore', message='.*Ignoring.*index file.*')
        warnings.filterwarnings('ignore', message='.*incompatible.*')
        
        import xarray as xr
        
        # Check if we should use local files
        if USE_LOCAL_FILES:
            # Build the file path based on pattern
            file_parts = {
                'YYYY': date.strftime('%Y'),
                'MM': date.strftime('%m'),
                'DD': date.strftime('%d'),
                'HH': date.strftime('%H'),
                'YY': date.strftime('%y'),
            }
            
            # Build subdirectory if pattern specified
            if SUBDIR_PATTERN:
                subdir = SUBDIR_PATTERN.format(**file_parts)
                base_path = os.path.join(LOCAL_HRRR_DIR, subdir)
            else:
                base_path = LOCAL_HRRR_DIR
            
            # Build filename
            filename = FILE_NAME_PATTERN.format(**file_parts)
            filepath = os.path.join(base_path, filename)
            
            if os.path.exists(filepath):
                if verbose:
                    print(f"    📁 Loading local file: {os.path.basename(filepath)}")
                
                # Open the file
                # For monthly files, we need to select the specific time
                if MONTHLY_FILES:
                    # Try multiple approaches for opening monthly files
                    ds = None
                    
                    # Method 1: Try cfgrib with strict filtering
                    try:
                        # Suppress warnings about incompatible index files
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            ds = xr.open_dataset(filepath, engine='cfgrib',
                                                backend_kwargs={
                                                    'filter_by_keys': {
                                                        'typeOfLevel': 'heightAboveGround', 
                                                        'level': 10,
                                                        'stepType': 'instant'
                                                    },
                                                    'errors': 'ignore'
                                                })
                        if verbose:
                            print(f"    ✓ Opened with cfgrib")
                    except Exception as e1:
                        if verbose:
                            print(f"    cfgrib failed, trying pygrib...")
                        
                        # Method 2: Use pygrib directly
                        try:
                            import pygrib
                            
                            # Open with pygrib
                            grbs = pygrib.open(filepath)
                            
                            # Find messages for 10m wind at the desired time
                            target_timestamp = date.replace(minute=0, second=0, microsecond=0)
                            
                            u_msg = None
                            v_msg = None
                            
                            for grb in grbs:
                                try:
                                    # Check if it's 10m wind component
                                    if grb.level == 10 and grb.typeOfLevel == 'heightAboveGround':
                                        # Get valid time (analysis time + forecast hour)
                                        grb_time = grb.validDate
                                        
                                        # Only the requested hour will do
                                        if grb_time == target_timestamp:
                                            if 'U component of wind' in str(grb):
                                                u_msg = grb
                                            elif 'V component of wind' in str(grb):
                                                v_msg = grb
                                        
                                        # If we found both, we're done
                                        if u_msg and v_msg:
                                            break
                                except:
                                    continue
                            
                            grbs.close()
                            
                            if not u_msg or not v_msg:
                                if verbose:
                                    print(f"    ⚠️  Could not find wind data for {date}")
                                return None
                            
                            # Get the data
                            u_data, lats, lons = u_msg.data()
                            v_data, _, _ = v_msg.data()
                            
                            # Find nearest grid point
                            target_lon = lon if lon >= 0 else lon + 360
                            distances = np.sqrt((lats - lat)**2 + (lons - target_lon)**2)
                            min_idx = distances.argmin()
                            
                            if distances.ndim == 2:
                                y_idx, x_idx = np.unravel_index(min_idx, distances.shape)
                            else:
                                y_idx = 0
                                x_idx = min_idx
                            
                            # Extract values
                            u10 = float(u_data[y_idx, x_idx] if u_data.ndim == 2 else u_data[x_idx])
                            v10 = float(v_data[y_idx, x_idx] if v_data.ndim == 2 else v_data[x_idx])
                            
                            # Calculate wind speed and true direction
                            grid_lon = lons[y_idx, x_idx] if lons.ndim == 2 else lons[x_idx]
                            wspd_ms, wdir_deg = model_wind(u10, v10, float(grid_lon))
                            wspd_kts = wspd_ms * 1.944  # m/s to knots
                            
                            if verbose:
                                print(f"    ✓ Extracted with pygrib: {wspd_kts:.1f} kts")
                            
                            return {
                                'model_wspd_kts': wspd_kts,
                                'model_wdir_deg': wdir_deg,
                                'model_time': date
                            }
                            
                        except Exception as e2:
                            if verbose:
                                print(f"    pygrib also failed: {e2}")
                            return None
                    
                    # If we get here with cfgrib, process normally
                    if ds is not None:
                        ds_time = select_hour(ds, pd.Timestamp(date).floor('h'))
                        if ds_time is None:
                            if verbose:
                                print(f"    ⚠️  Hour not in file: {date}")
                            return None
                        
                        # Get lat/lon grid
                        lats = ds['latitude'].values
                        lons = ds['longitude'].values
                        
                        # Find nearest grid point
                        target_lon = lon if lon >= 0 else lon + 360
                        distances = np.sqrt((lats - lat)**2 + (lons - target_lon)**2)
                        min_idx_flat = distances.argmin()
                        
                        if distances.ndim == 2:
                            y_idx, x_idx = np.unravel_index(min_idx_flat, distances.shape)
                        else:
                            y_idx = 0
                            x_idx = min_idx_flat
                        
                        # Find U and V wind components
                        u_var = None
                        v_var = None
                        for var_name in ds_time.data_vars:
                            var_lower = var_name.lower()
                            if 'u' in var_lower and ('10' in var_name or 'grd' in var_lower):
                                u_var = var_name
                            if 'v' in var_lower and ('10' in var_name or 'grd' in var_lower):
                                v_var = var_name
                        
                        if not u_var or not v_var:
                            if verbose:
                                print(f"    ⚠️  Could not find wind variables")
                            return None
                        
                        # Extract wind components
                        u10 = float(ds_time[u_var].isel(y=y_idx, x=x_idx).values)
                        v10 = float(ds_time[v_var].isel(y=y_idx, x=x_idx).values)
                        
                        # Calculate wind speed and true direction
                        grid_lon = lons[y_idx, x_idx] if lons.ndim == 2 else lons[x_idx]
                        wspd_ms, wdir_deg = model_wind(u10, v10, float(grid_lon))
                        wspd_kts = wspd_ms * 1.944  # m/s to knots
                        
                        ds.close()
                        
                        if verbose:
                            print(f"    ✓ Extracted: {wspd_kts:.1f} kts at {wdir_deg:.0f}°")
                        
                        return {
                            'model_wspd_kts': wspd_kts,
                            'model_wdir_deg': wdir_deg,
                            'model_time': date
                        }
                
                else:
                    # For hourly files, simpler process
                    ds = xr.open_dataset(filepath, engine='cfgrib')
                    
                    # Rest of processing same as above...
                    # [Code for hourly files would go here if needed]
                    
                    ds.close()
            else:
                if verbose:
                    print(f"    ⚠️  Local file not found: {filepath}")
        
        # If we get here and USE_LOCAL_FILES is False, download via Herbie
        if not USE_LOCAL_FILES:
            H = Herbie(
                date,
                model='hrrr',
                product='sfc',
                fxx=0  # Analysis time (F00)
            )
            
            # Download and read wind data
            ds = H.xarray(variable)
            
            # Find nearest grid point
            ds_point = ds.sel(latitude=lat, longitude=lon, method='nearest')
            
            # Extract wind components
            u10 = float(ds_point['u10'].values)
            v10 = float(ds_point['v10'].values)
            
            # Calculate wind speed and true direction
            wspd_ms, wdir_deg = model_wind(u10, v10, float(ds_point['longitude'].values))
            wspd_kts = wspd_ms * 1.944  # m/s to knots
            
            return {
                'model_wspd_kts': wspd_kts,
                'model_wdir_deg': wdir_deg,
                'model_time': date
            }
            
    except Exception as e:
        if verbose:
            print(f"    ⚠️  Error: {e}")
        return None

def compare_obs_vs_model(obs_df, model_df):
    """
    Compare observations and model forecasts.
    Uses height-corrected wind speeds for comparison.
    
    Args:
        obs_df: DataFrame with observation data (datetime index)
                Must include 'obs_wspd_corrected_kts' column
        model_df: DataFrame with model data (datetime index)
    
    Returns:
        tuple: (combined_df, statistics_dict)
    """
    
    # Merge on index (datetime)
    combined = obs_df.join(model_df, how='inner')
    
    if len(combined) == 0:
        print("⚠️  No overlapping timestamps between observations and model")
        return None
    
    # Use corrected wind speed for comparison (if available, otherwise use raw)
    obs_wspd_col = 'obs_wspd_corrected_kts' if 'obs_wspd_corrected_kts' in combined.columns else 'obs_wspd_kts'
    
    # Calculate differences using corrected observations
    combined['wspd_diff_kts'] = combined['model_wspd_kts'] - combined[obs_wspd_col]
    combined['wspd_abs_error_kts'] = abs(combined['wspd_diff_kts'])
    
    # Calculate wind direction differences (circular) - only if data exists
    if ('obs_wdir_deg' in combined.columns and 'model_wdir_deg' in combined.columns and
        combined['obs_wdir_deg'].notna().sum() > 0 and combined['model_wdir_deg'].notna().sum() > 0):
        # Calculate circular difference (handles 0/360 wraparound)
        diff = combined['model_wdir_deg'] - combined['obs_wdir_deg']
        # Adjust to [-180, 180] range
        combined['wdir_diff_deg'] = ((diff + 180) % 360) - 180
        combined['wdir_abs_error_deg'] = abs(combined['wdir_diff_deg'])
        has_valid_wdir = True
    else:
        has_valid_wdir = False
    
    # Calculate statistics
    stats = {
        'n_points': len(combined),
        'mean_obs_wspd': combined[obs_wspd_col].mean(),
        'mean_model_wspd': combined['model_wspd_kts'].mean(),
        'mean_bias': combined['wspd_diff_kts'].mean(),
        'std_bias': combined['wspd_diff_kts'].std(),
        'mean_abs_error': combined['wspd_abs_error_kts'].mean(),
        'rmse': np.sqrt((combined['wspd_diff_kts']**2).mean()),
        'correlation': combined[obs_wspd_col].corr(combined['model_wspd_kts']),
        'obs_column_used': obs_wspd_col,  # Track which column was used
    }
    
    # Add wind direction statistics if available
    if has_valid_wdir and 'wdir_diff_deg' in combined.columns:
        # Calculate circular mean for wind direction
        obs_wdir_rad = np.radians(combined['obs_wdir_deg'].dropna())
        model_wdir_rad = np.radians(combined['model_wdir_deg'].dropna())
        
        stats['mean_obs_wdir'] = np.degrees(np.arctan2(
            np.sin(obs_wdir_rad).mean(),
            np.cos(obs_wdir_rad).mean()
        )) % 360
        
        stats['mean_model_wdir'] = np.degrees(np.arctan2(
            np.sin(model_wdir_rad).mean(),
            np.cos(model_wdir_rad).mean()
        )) % 360
        
        stats['mean_wdir_bias'] = combined['wdir_diff_deg'].mean()
        stats['std_wdir_bias'] = combined['wdir_diff_deg'].std()
        stats['mean_wdir_abs_error'] = combined['wdir_abs_error_deg'].mean()
        stats['wdir_rmse'] = np.sqrt((combined['wdir_diff_deg']**2).mean())
    
    return combined, stats

def create_comparison_plots(combined, station_id, location_name, stats):
    """
    Create comprehensive comparison visualizations including wind direction.
    Shows both raw and height-corrected observations.
    
    Layout (alphabetically labeled):
    Row 1: (A) Time series, (B) Statistics text
    Row 2: (C) Error histogram, (D) Speed scatter  
    Row 3: (E) Direction histogram, (F) Direction scatter
    Row 4: (G) Diurnal pattern, (H) Speed error vs speed
    """
    
    # Check if we have corrected data
    has_corrected = 'obs_wspd_corrected_kts' in combined.columns
    obs_wspd_col = 'obs_wspd_corrected_kts' if has_corrected else 'obs_wspd_kts'
    
    # Check if we have wind direction data with valid values
    has_wdir = ('wdir_diff_deg' in combined.columns and 
                'obs_wdir_deg' in combined.columns and 
                'model_wdir_deg' in combined.columns and
                combined['obs_wdir_deg'].notna().sum() > 0 and
                combined['model_wdir_deg'].notna().sum() > 0)
    
    # Create figure with 4 rows
    fig, axes = plt.subplots(4, 2, figsize=(16, 18))
    
    # Build title with height correction info
    title = f'HRRR Model vs Buoy Observations (Hourly Averages) - {location_name} ({station_id})\n'
    title += f'Data from {START_DATE} onwards'
    if has_corrected:
        buoy_height = ANEMOMETER_HEIGHTS.get(station_id, 5.0)
        title += f' | Height Correction: {buoy_height}m→{HRRR_HEIGHT}m ({HEIGHT_CORRECTION_METHOD})'
    
    fig.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
    
    # ========================================================================
    # (A) TOP LEFT - Time series comparison with year-only labels
    # ========================================================================
    ax = axes[0, 0]
    
    # Show raw observations if we have corrected data
    if has_corrected and 'obs_wspd_kts' in combined.columns:
        ax.plot(combined.index, combined['obs_wspd_kts'], 'o-', 
                label='Observed (Raw)', alpha=0.3, markersize=2, linewidth=0.5, color='gray')
        ax.plot(combined.index, combined[obs_wspd_col], 'o-', 
                label=f'Observed (Corrected to {HRRR_HEIGHT}m)', alpha=0.6, markersize=3, linewidth=1, color='blue')
    else:
        ax.plot(combined.index, combined[obs_wspd_col], 'o-', 
                label='Observed', alpha=0.6, markersize=3, linewidth=1)
    
    ax.plot(combined.index, combined['model_wspd_kts'], 's-', 
            label='HRRR Model', alpha=0.6, markersize=3, linewidth=1)
    
    # Format x-axis to show only years
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.xaxis.set_minor_locator(mdates.MonthLocator())
    
    ax.set_xlabel('Year')
    ax.set_ylabel('Wind Speed (knots)')
    ax.set_title('(A) Wind Speed: Time Series Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # ========================================================================
    # (B) TOP RIGHT - Statistics summary
    # ========================================================================
    ax = axes[0, 1]
    ax.axis('off')
    
    if 'mean_wdir_bias' in stats:
        stats_text = f"""
    WIND SPEED STATISTICS
    ═══════════════════════════════
    Sample Size:          {stats['n_points']:,} points
    
    Mean Observed:        {stats['mean_obs_wspd']:.2f} kts
    Mean Model:           {stats['mean_model_wspd']:.2f} kts
    
    Mean Bias:            {stats['mean_bias']:.2f} kts
    Std Dev of Bias:      {stats['std_bias']:.2f} kts
    Mean Absolute Error:  {stats['mean_abs_error']:.2f} kts
    RMSE:                 {stats['rmse']:.2f} kts
    Correlation (R):      {stats['correlation']:.3f}
    R-squared:            {stats['correlation']**2:.3f}
    
    WIND DIRECTION STATISTICS
    ═══════════════════════════════
    Mean Obs Direction:   {stats['mean_obs_wdir']:.1f}°
    Mean Model Direction: {stats['mean_model_wdir']:.1f}°
    
    Mean Bias:            {stats['mean_wdir_bias']:.1f}°
    Std Dev of Bias:      {stats['std_wdir_bias']:.1f}°
    Mean Absolute Error:  {stats['mean_wdir_abs_error']:.1f}°
    RMSE:                 {stats['wdir_rmse']:.1f}°
    
    ═══════════════════════════════
    Date Range: {combined.index.min().strftime('%Y-%m-%d')} to
                {combined.index.max().strftime('%Y-%m-%d')}
    """
    else:
        stats_text = f"""
    WIND SPEED STATISTICS
    ═══════════════════════════════
    
    Sample Size:          {stats['n_points']:,} points
    
    Mean Observed:        {stats['mean_obs_wspd']:.2f} knots
    Mean Model:           {stats['mean_model_wspd']:.2f} knots
    
    Mean Bias:            {stats['mean_bias']:.2f} knots
    Std Dev of Bias:      {stats['std_bias']:.2f} knots
    Mean Absolute Error:  {stats['mean_abs_error']:.2f} knots
    RMSE:                 {stats['rmse']:.2f} knots
    
    Correlation (R):      {stats['correlation']:.3f}
    R-squared:            {stats['correlation']**2:.3f}
    
    ═══════════════════════════════
    Date Range:
    {combined.index.min().strftime('%Y-%m-%d')} to
    {combined.index.max().strftime('%Y-%m-%d')}
    
    (Wind direction data not available)
    """
    
    ax.text(0.1, 0.5, stats_text, transform=ax.transAxes,
           fontsize=9, verticalalignment='center',
           fontfamily='monospace',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    ax.set_title('(B) Summary Statistics')
    
    # ========================================================================
    # (C) ROW 2 LEFT - Error distribution histogram
    # ========================================================================
    ax = axes[1, 0]
    n, bins, patches = ax.hist(combined['wspd_diff_kts'], bins=30, edgecolor='black', alpha=0.7)
    ax.axvline(0, color='red', linestyle='--', linewidth=2, label='Zero Error')
    ax.axvline(stats['mean_bias'], color='blue', linestyle='--', linewidth=2, 
              label=f'Mean Bias = {stats["mean_bias"]:.2f} kts')
    
    # Add standard deviation lines
    std_dev = combined['wspd_diff_kts'].std()
    ax.axvline(stats['mean_bias'] + std_dev, color='green', linestyle=':', linewidth=2, 
              label=f'+1σ = {stats["mean_bias"] + std_dev:.2f} kts')
    ax.axvline(stats['mean_bias'] - std_dev, color='green', linestyle=':', linewidth=2,
              label=f'-1σ = {stats["mean_bias"] - std_dev:.2f} kts')
    ax.axvline(stats['mean_bias'] + 2*std_dev, color='orange', linestyle=':', linewidth=1.5, alpha=0.7,
              label=f'+2σ = {stats["mean_bias"] + 2*std_dev:.2f} kts')
    ax.axvline(stats['mean_bias'] - 2*std_dev, color='orange', linestyle=':', linewidth=1.5, alpha=0.7,
              label=f'-2σ = {stats["mean_bias"] - 2*std_dev:.2f} kts')
    
    ax.set_xlabel('Model - Observed Wind Speed (knots)')
    ax.set_ylabel('Frequency')
    ax.set_title(f'(C) Wind Speed Error Distribution (σ = {std_dev:.2f} kts)')
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(True, alpha=0.3)
    
    # ========================================================================
    # (D) ROW 2 RIGHT - Wind speed scatter plot
    # ========================================================================
    ax = axes[1, 1]
    ax.scatter(combined[obs_wspd_col], combined['model_wspd_kts'], 
              alpha=0.5, s=20)
    
    # Add 1:1 line
    min_val = min(combined[obs_wspd_col].min(), combined['model_wspd_kts'].min())
    max_val = max(combined[obs_wspd_col].max(), combined['model_wspd_kts'].max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', label='1:1 Line')
    
    # Add best fit line
    from scipy.stats import linregress
    slope, intercept, r_value, p_value, std_err = linregress(
        combined[obs_wspd_col], combined['model_wspd_kts']
    )
    x_line = np.array([min_val, max_val])
    y_line = slope * x_line + intercept
    ax.plot(x_line, y_line, 'g-', label=f'Fit: y={slope:.2f}x+{intercept:.2f}')
    
    obs_label = f'Observed (at {HRRR_HEIGHT}m)' if has_corrected else 'Observed'
    ax.set_xlabel(f'{obs_label} Wind Speed (knots)')
    ax.set_ylabel('Model Wind Speed (knots)')
    ax.set_title(f'(D) Wind Speed: Scatter Plot (R²={r_value**2:.3f})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    # ========================================================================
    # (E) ROW 3 LEFT - Wind direction error distribution
    # ========================================================================
    ax = axes[2, 0]
    if has_wdir:
        # Filter out NaN values
        wdir_diff_valid = combined['wdir_diff_deg'].dropna()
        
        if len(wdir_diff_valid) > 0:
            n, bins, patches = ax.hist(wdir_diff_valid, bins=36, edgecolor='black', alpha=0.7)
            ax.axvline(0, color='red', linestyle='--', linewidth=2, label='Zero Error')
            
            mean_wdir_bias = wdir_diff_valid.mean()
            std_dev_wdir = wdir_diff_valid.std()
            
            ax.axvline(mean_wdir_bias, color='blue', linestyle='--', linewidth=2, 
                      label=f"Mean Bias = {mean_wdir_bias:.1f}°")
            
            # Add standard deviation lines
            ax.axvline(mean_wdir_bias + std_dev_wdir, color='green', linestyle=':', linewidth=2, 
                      label=f'+1σ = {mean_wdir_bias + std_dev_wdir:.1f}°')
            ax.axvline(mean_wdir_bias - std_dev_wdir, color='green', linestyle=':', linewidth=2,
                      label=f'-1σ = {mean_wdir_bias - std_dev_wdir:.1f}°')
            
            ax.set_xlabel('Model - Observed Wind Direction (°)')
            ax.set_ylabel('Frequency')
            ax.set_title(f'(E) Wind Direction Error Distribution (σ = {std_dev_wdir:.1f}°)')
            ax.legend(fontsize=8, loc='upper left')
            ax.grid(True, alpha=0.3)
            ax.set_xlim(-180, 180)
        else:
            ax.text(0.5, 0.5, 'Wind Direction Data\nNot Available', 
                   transform=ax.transAxes, ha='center', va='center',
                   fontsize=14, color='gray')
            ax.set_title('(E) Wind Direction Error Distribution')
            ax.axis('off')
    else:
        ax.text(0.5, 0.5, 'Wind Direction Data\nNot Available', 
               transform=ax.transAxes, ha='center', va='center',
               fontsize=14, color='gray')
        ax.set_title('(E) Wind Direction Error Distribution')
        ax.axis('off')
    
    # ========================================================================
    # (F) ROW 3 RIGHT - Wind direction scatter plot
    # ========================================================================
    ax = axes[2, 1]
    if has_wdir:
        # Filter out NaN values for plotting
        valid_mask = combined['obs_wdir_deg'].notna() & combined['model_wdir_deg'].notna()
        obs_wdir_valid = combined.loc[valid_mask, 'obs_wdir_deg']
        model_wdir_valid = combined.loc[valid_mask, 'model_wdir_deg']
        
        if len(obs_wdir_valid) > 0:
            ax.scatter(obs_wdir_valid, model_wdir_valid, alpha=0.5, s=20)
            
            # Add 1:1 line
            ax.plot([0, 360], [0, 360], 'r--', label='1:1 Line', linewidth=2)
            
            ax.set_xlabel('Observed Wind Direction (°)')
            ax.set_ylabel('Model Wind Direction (°)')
            ax.set_title('(F) Wind Direction: Scatter Plot')
            ax.set_xlim(0, 360)
            ax.set_ylim(0, 360)
            ax.set_aspect('equal')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Add directional labels
            ax.set_xticks([0, 90, 180, 270, 360])
            ax.set_xticklabels(['N/0°', 'E/90°', 'S/180°', 'W/270°', 'N/360°'])
            ax.set_yticks([0, 90, 180, 270, 360])
            ax.set_yticklabels(['N/0°', 'E/90°', 'S/180°', 'W/270°', 'N/360°'])
        else:
            ax.text(0.5, 0.5, 'Wind Direction Data\nNot Available', 
                   transform=ax.transAxes, ha='center', va='center',
                   fontsize=14, color='gray')
            ax.set_title('(F) Wind Direction: Scatter Plot')
            ax.axis('off')
    else:
        ax.text(0.5, 0.5, 'Wind Direction Data\nNot Available', 
               transform=ax.transAxes, ha='center', va='center',
               fontsize=14, color='gray')
        ax.set_title('(F) Wind Direction: Scatter Plot')
        ax.axis('off')
    
    # ========================================================================
    # (G) ROW 4 LEFT - Diurnal error pattern as 2D histogram
    # ========================================================================
    ax = axes[3, 0]
    combined_copy = combined.copy()
    combined_copy['hour'] = combined_copy.index.hour
    
    # Create 2D histogram data
    hours = combined_copy['hour'].values
    errors = combined_copy['wspd_diff_kts'].values
    
    # Define bins
    hour_bins = np.arange(-0.5, 24.5, 1)  # Bins centered on each hour
    error_bins = np.arange(-7.5, 7.75, 0.5)  # 0.5 kt bins, range -7.5 to +7.5
    
    # Create 2D histogram
    hist, xedges, yedges = np.histogram2d(hours, errors, bins=[hour_bins, error_bins])
    
    # Plot as heatmap
    X, Y = np.meshgrid(xedges, yedges)
    pcm = ax.pcolormesh(X, Y, hist.T, cmap='YlOrRd', shading='auto')
    
    # Add colorbar
    cbar = plt.colorbar(pcm, ax=ax)
    cbar.set_label('Observations per bin', rotation=270, labelpad=15)
    
    # Overlay mean bias line
    hourly_bias = combined_copy.groupby('hour')['wspd_diff_kts'].mean()
    hours_mean = hourly_bias.index.tolist()
    ax.plot(hours_mean, hourly_bias.values, 'cyan', linewidth=2.5, 
            label='Mean Bias', marker='o', markersize=4)
    
    # Add zero error reference line
    ax.axhline(0, color='blue', linestyle='--', linewidth=2, label='Zero Error', alpha=0.8)
    
    ax.set_xlabel('Hour of Day (UTC)')
    ax.set_ylabel('Model Error (knots)')
    ax.set_title('(G) Wind Speed: Diurnal Error Pattern (2D Histogram)')
    ax.set_xticks(range(0, 24, 3))
    ax.set_xticklabels([f'{h:02d}' for h in range(0, 24, 3)])
    ax.set_xlim(-0.5, 23.5)
    ax.set_ylim(-7.5, 7.5)
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3, linewidth=0.5)
    
    # ========================================================================
    # (H) ROW 4 RIGHT - Error vs observed wind speed
    # ========================================================================
    ax = axes[3, 1]
    ax.scatter(combined[obs_wspd_col], combined['wspd_diff_kts'], alpha=0.5, s=20, label='Data')
    ax.axhline(0, color='red', linestyle='--', linewidth=2)
    
    # Fit a polynomial curve (2nd order)
    coeffs = np.polyfit(combined['obs_wspd_kts'], combined['wspd_diff_kts'], 2)
    poly_fit = np.poly1d(coeffs)
    
    # Generate smooth curve
    wspd_range = np.linspace(combined['obs_wspd_kts'].min(), 
                             combined['obs_wspd_kts'].max(), 100)
    error_fit = poly_fit(wspd_range)
    
    ax.plot(wspd_range, error_fit, 'b-', linewidth=2, 
           label=f'Fit: y = {coeffs[0]:.4f}x² + {coeffs[1]:.3f}x + {coeffs[2]:.2f}')
    
    # Add binned mean error for visual reference
    bins_wspd = pd.cut(combined['obs_wspd_kts'], bins=10)
    binned_error = combined.groupby(bins_wspd)['wspd_diff_kts'].mean()
    bin_centers = [interval.mid for interval in binned_error.index]
    ax.plot(bin_centers, binned_error.values, 'go-', linewidth=2, markersize=8,
           label='Binned Mean Error', alpha=0.7)
    
    ax.set_xlabel('Observed Wind Speed (knots)')
    ax.set_ylabel('Model Error (knots)')
    ax.set_title('(H) Wind Speed Error vs Wind Speed')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout(rect=[0, 0, 1, 0.995])
    
    return fig

def process_single_buoy(station_id, obs_csv_dir='lake_huron_analysis_output'):
    """
    Process a single buoy: load observations, get HRRR data, compare, and save results
    
    Args:
        station_id: Buoy station ID
        obs_csv_dir: Directory containing observation CSV files
    
    Returns:
        bool: True if successful, False otherwise
    """
    
    print(f"\n{'='*60}")
    print(f"Processing Buoy: {station_id} - {BUOY_NAMES.get(station_id, 'Unknown')}")
    print(f"{'='*60}")
    
    # Check if we should process this buoy
    if not BUOYS_TO_PROCESS.get(station_id, False):
        print(f"⚠️  Buoy {station_id} is disabled in configuration, skipping...")
        return False
    
    # Check if location is defined
    if station_id not in BUOY_LOCATIONS:
        print(f"⚠️  Location not defined for {station_id}, skipping...")
        return False
    
    location_name = BUOY_NAMES.get(station_id, station_id)
    
    # Path to observation CSV
    obs_csv = os.path.join(obs_csv_dir, f'lake_huron_{station_id}_data.csv')
    
    if not os.path.exists(obs_csv):
        print(f"⚠️  Observation file not found: {obs_csv}")
        print(f"    Skipping {station_id}")
        return False
    
    # Load observations
    obs_df = load_buoy_observations(obs_csv, station_id)
    
    if obs_df is None:
        return False
    
    # Apply height correction to match HRRR height
    obs_df = apply_height_correction(obs_df, station_id, method=HEIGHT_CORRECTION_METHOD)
    
    # Get buoy location
    lat, lon = BUOY_LOCATIONS[station_id]
    
    # Download HRRR data for ALL observation times
    print(f"\nProcessing HRRR model data for {len(obs_df)} hourly observations...")
    print(f"Batching by month for efficiency...")
    
    # Group observations by month
    obs_df_copy = obs_df.copy()
    obs_df_copy['year_month'] = obs_df_copy.index.to_period('M')
    
    grouped = obs_df_copy.groupby('year_month')
    
    print(f"Found {len(grouped)} unique months to process")
    
    model_data_list = []
    failed_count = 0
    missing_count = 0
    
    # Process each month's file once
    for month_period, month_obs in grouped:
        year_month = month_period.strftime('%Y-%m')
        print(f"\n  Processing {year_month}: {len(month_obs)} hourly observations")
        
        # Build filepath for this month
        file_parts = {
            'YYYY': month_period.strftime('%Y'),
            'MM': month_period.strftime('%m'),
        }
        
        if SUBDIR_PATTERN:
            subdir = SUBDIR_PATTERN.format(**file_parts)
            base_path = os.path.join(LOCAL_HRRR_DIR, subdir)
        else:
            base_path = LOCAL_HRRR_DIR
        
        filename = FILE_NAME_PATTERN.format(**file_parts)
        filepath = os.path.join(base_path, filename)
        
        if not os.path.exists(filepath):
            print(f"    ⚠️  File not found: {filepath}")
            failed_count += len(month_obs)
            continue
        
        try:
            # Open file ONCE for this month
            print(f"    Opening {filename}...")
            
            import xarray as xr
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ds = xr.open_dataset(filepath, engine='cfgrib',
                                    backend_kwargs={
                                        'filter_by_keys': {
                                            'typeOfLevel': 'heightAboveGround', 
                                            'level': 10,
                                            'stepType': 'instant'
                                        },
                                        'errors': 'ignore'
                                    })
            
            # Get lat/lon grid once
            lats = ds['latitude'].values
            lons = ds['longitude'].values
            
            # Find nearest grid point once for this buoy
            target_lon = lon if lon >= 0 else lon + 360
            distances = np.sqrt((lats - lat)**2 + (lons - target_lon)**2)
            min_idx_flat = distances.argmin()
            
            if distances.ndim == 2:
                y_idx, x_idx = np.unravel_index(min_idx_flat, distances.shape)
            else:
                y_idx = 0
                x_idx = min_idx_flat
            
            print(f"    Extracting data at grid point y={y_idx}, x={x_idx}")
            
            # Find U and V variables
            u_var = None
            v_var = None
            for var_name in ds.data_vars:
                var_lower = var_name.lower()
                if 'u' in var_lower and ('10' in var_name or 'grd' in var_lower):
                    u_var = var_name
                if 'v' in var_lower and ('10' in var_name or 'grd' in var_lower):
                    v_var = var_name
            
            if not u_var or not v_var:
                print(f"    ⚠️  Could not find wind variables")
                failed_count += len(month_obs)
                ds.close()
                continue
            
            # Process all observations for this month
            month_success = 0
            month_missing = 0
            for obs_time in month_obs.index:
                try:
                    ds_time = select_hour(ds, obs_time)
                    if ds_time is None:
                        month_missing += 1
                        continue
                    
                    # Extract wind components
                    u10 = float(ds_time[u_var].isel(y=y_idx, x=x_idx).values)
                    v10 = float(ds_time[v_var].isel(y=y_idx, x=x_idx).values)
                    if not (np.isfinite(u10) and np.isfinite(v10)):
                        month_missing += 1
                        continue
                    
                    # Calculate wind speed and true direction
                    grid_lon = lons[y_idx, x_idx] if lons.ndim == 2 else lons[x_idx]
                    wspd_ms, wdir_deg = model_wind(u10, v10, float(grid_lon))
                    wspd_kts = wspd_ms * 1.944
                    
                    model_data_list.append({
                        'model_wspd_kts': wspd_kts,
                        'model_wdir_deg': wdir_deg,
                        'model_time': obs_time
                    })
                    month_success += 1
                    
                except Exception as e:
                    failed_count += 1
                    if failed_count <= 3:
                        print(f"    ⚠️  Failed for {obs_time}: {e}")
            
            print(f"    ✓ Extracted {month_success}/{len(month_obs)} hourly observations")
            if month_missing:
                print(f"    ⚠️  Skipped {month_missing} hours that are not in the file")
                missing_count += month_missing
            ds.close()
            
        except Exception as e:
            print(f"    ⚠️  Error processing {filename}: {e}")
            failed_count += len(month_obs)
    
    print(f"\n✓ Successfully retrieved {len(model_data_list)} hourly model data points")
    print(f"⚠️  Failed to retrieve {failed_count} hourly model data points")
    print(f"⚠️  Skipped {missing_count} observation hours with no model data in the files")
    
    if not model_data_list:
        print("⚠️  No model data could be retrieved")
        return False
    
    # Create model DataFrame
    model_df = pd.DataFrame(model_data_list)
    model_df = model_df.set_index('model_time')
    
    # Compare
    result = compare_obs_vs_model(obs_df, model_df)
    
    if result is None:
        print("\n⚠️  Comparison failed - no overlapping data")
        return False
    
    combined, stats = result
    
    # Create visualizations
    fig = create_comparison_plots(combined, station_id, location_name, stats)
    
    # Save
    output_dir = 'hrrr_comparison_output'
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = os.path.join(output_dir, f'hrrr_vs_buoy_{station_id}_2015plus.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\n✓ Saved plot: {output_file}")
    
    # Save comparison data
    csv_file = os.path.join(output_dir, f'hrrr_vs_buoy_{station_id}_data_2015plus.csv')
    combined.to_csv(csv_file)
    print(f"✓ Saved data: {csv_file}")
    
    # Close the figure to free memory
    plt.close(fig)
    
    return True

def main():
    """
    Main function - processes all enabled buoys
    Uses data from 2015 onwards
    """
    
    print("="*60)
    print("HRRR Model vs Buoy Observation Comparison - MULTI-BUOY")
    print(f"Data Period: {START_DATE} onwards")
    print("="*60)
    
    if not HERBIE_AVAILABLE:
        print("\n⚠️  This is a DEMONSTRATION script")
        print("To actually run it, you need to:")
        print("1. pip install herbie-data")
        print("2. Have buoy observation CSV files from your analysis")
        print("\nThis script shows you HOW to do the comparison,")
        print("but you'll need to download HRRR data for your dates.")
        print("\nSee the code for implementation details!")
        return
    
    # Get list of buoys to process
    buoys_enabled = [bid for bid, enabled in BUOYS_TO_PROCESS.items() if enabled]
    
    if not buoys_enabled:
        print("\n⚠️  No buoys are enabled in BUOYS_TO_PROCESS configuration")
        print("Enable at least one buoy by setting it to True in the configuration section")
        return
    
    print(f"\nBuoys to process: {', '.join(buoys_enabled)}")
    print(f"Total: {len(buoys_enabled)} buoys")
    
    # Process each buoy
    successful = []
    failed = []
    
    for station_id in buoys_enabled:
        try:
            success = process_single_buoy(station_id)
            if success:
                successful.append(station_id)
            else:
                failed.append(station_id)
        except Exception as e:
            print(f"\n✗ Error processing {station_id}: {e}")
            failed.append(station_id)
    
    # Summary
    print("\n" + "="*60)
    print("PROCESSING COMPLETE - SUMMARY")
    print("="*60)
    print(f"\n✓ Successfully processed: {len(successful)} buoys")
    if successful:
        for buoy in successful:
            print(f"  - {buoy}: {BUOY_NAMES.get(buoy, 'Unknown')}")
    
    if failed:
        print(f"\n⚠️  Failed to process: {len(failed)} buoys")
        for buoy in failed:
            print(f"  - {buoy}: {BUOY_NAMES.get(buoy, 'Unknown')}")
    
    print(f"\nAll comparisons used data from {START_DATE} onwards")
    print("="*60)

if __name__ == "__main__":
    main()
