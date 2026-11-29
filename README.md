# hrrr-noaa-buoy-correlation-analysis

Python-based tool for validating NOAA HRRR (High-Resolution Rapid Refresh) weather model forecasts against observed buoy data from Lake Huron stations. Provides detailed statistical comparisons and visualizations to assess model accuracy.

## Features

- **Multi-Buoy Support** - Analyze multiple NOAA and Canadian buoy stations simultaneously
- **Height Normalization** - Three correction methods to match buoy and model measurement heights
- **Local GRIB File Support** - Process monthly aggregated HRRR files for fast batch analysis
- **Hourly Resampling** - Statistically valid comparison by averaging 10-minute observations to hourly
- **Comprehensive Statistics** - RMSE, MAE, bias, correlation for both wind speed and direction
- **8-Panel Visualizations** - Time series, scatter plots, error distributions, diurnal patterns
- **Circular Statistics** - Proper handling of wind direction wraparound (0°/360°)
- **Parallel Processing** - Configurable worker threads for faster GRIB file extraction

## Background

### HRRR Model
The High-Resolution Rapid Refresh (HRRR) is a NOAA weather model featuring:
- **3 km horizontal resolution** - High-detail forecasts
- **Hourly updates** - Frequent forecast cycles
- **F00 "Analysis"** - Nowcast/time-zero analysis (what the model thinks is happening now)
- **Available 2014-present** - Long historical record

### Use Case
This tool validates HRRR model performance by comparing its wind forecasts to actual buoy observations, helping:
- Assess model accuracy for sailing race planning
- Identify systematic biases in model predictions
- Understand diurnal and speed-dependent error patterns
- Determine confidence levels for operational forecasting

## Installation

### Prerequisites

- Python 3.7+
- pip package manager

### Core Dependencies

```bash
pip install pandas matplotlib seaborn numpy scipy herbie-data
```

### Optional (for local GRIB files)

```bash
pip install pygrib xarray cfgrib
```

### Requirements File

Create `requirements.txt`:
```
pandas>=2.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
numpy>=1.24.0
scipy>=1.10.0
herbie-data>=0.0.10
xarray>=2023.1.0
cfgrib>=0.9.10
pygrib>=2.1.4
```

Then install:
```bash
pip install -r requirements.txt
```

## Quick Start

### Prerequisites
You need buoy observation CSV files from the `buoy-wind-analysis` tool (see [related project](../buoy-wind-analysis/)).

### Basic Usage

1. **Configure buoys** (edit lines 69-75):
```python
BUOYS_TO_PROCESS = {
    'SRLM4': True,    # Spectacle Reef - enable
    '45003': True,    # North Lake Huron - enable
    '45008': False,   # South Lake Huron - disable for this run
}
```

2. **Set HRRR data source** (edit lines 121-134):
```python
LOCAL_HRRR_DIR = os.path.expanduser('~/Claude/data/HRRR')
USE_LOCAL_FILES = True  # or False to download via Herbie
FILE_NAME_PATTERN = 'hrrr_{YYYY}_{MM}.grib2'  # monthly files
```

3. **Run the analysis** from the folder that contains `lake_huron_analysis_output/` (the buoy CSVs):
```bash
python /path/to/hrrr_model_comparison.py
```

Output files saved to `./hrrr_comparison_output/`:
- High-resolution PNG comparison plots
- CSV files with matched observations and forecasts

### Using Local HRRR Files (Recommended)

For faster processing with historical data, use pre-downloaded monthly HRRR files:

**File Structure:**
```
~/Claude/data/HRRR/
├── hrrr_2015_07.grib2
├── hrrr_2015_08.grib2
├── hrrr_2020_07.grib2
└── ...
```

**Configuration:**
```python
LOCAL_HRRR_DIR = os.path.expanduser('~/Claude/data/HRRR')
USE_LOCAL_FILES = True
MONTHLY_FILES = True
FILE_NAME_PATTERN = 'hrrr_{YYYY}_{MM}.grib2'
NUM_WORKERS = 8  # parallel processing
```

### Downloading HRRR Data via Herbie

For real-time or small date ranges, download on-the-fly:

```python
USE_LOCAL_FILES = False
```

Herbie will automatically download hourly HRRR files as needed.

## Tests

```bash
pip install pytest
python -m pytest -q
```

The tests use made-up data and need no GRIB files or network.

## Configuration Options

### Height Correction Methods

Wind speeds are normalized from buoy anemometer height to HRRR's 10m standard. Choose method (line 115):

```python
HEIGHT_CORRECTION_METHOD = 'hybrid'  # RECOMMENDED
# Options: 'hybrid', 'power_law', 'logarithmic', 'none'
```

**Methods:**

| Method | Description | Best For |
|--------|-------------|----------|
| `hybrid` | Log profile for <5 m/s, power law for ≥5 m/s | Most accurate, all conditions |
| `power_law` | Simple power law with α=0.11 | Strong winds, neutral stability |
| `logarithmic` | Full log profile, z₀=0.0002m | Light winds, stable conditions |
| `none` | No correction (use if data pre-normalized) | Already at 10m |

**Formulas:**

*Power Law:*
```
V₂ = V₁ × (z₂/z₁)^α
where α = 0.11 for open water
```

*Logarithmic Profile:*
```
V₂ = V₁ × ln(z₂/z₀) / ln(z₁/z₀)
where z₀ = 0.0002m for open water
```

### Anemometer Heights

Update station-specific heights for accuracy (lines 102-108):

```python
ANEMOMETER_HEIGHTS = {
    'SRLM4': 30.0,   # Spectacle Reef lighthouse
    '45003': 3.6,    # Standard NDBC buoy
    '45008': 3.6,    # Standard NDBC buoy
    'C45149': 5.0,   # Canadian buoy
    '45209': 3.0,    # Lakeport
}
```

Find actual heights at: https://www.ndbc.noaa.gov/station_page.php?station={ID}

### Date Range

Configure analysis start date (line 142):

```python
START_DATE = '2015-01-01'  # Use data from 2015 onwards
```

The script uses all available data from this date forward.

## Lake Huron Buoy Stations

| Station | Location | Operator | Lat/Lon | Height |
|---------|----------|----------|---------|--------|
| SRLM4 | Spectacle Reef | NOAA | 45.87, -84.60 | 30.0m |
| 45003 | North Lake Huron | NOAA | 45.35, -82.85 | 3.6m |
| 45008 | South Lake Huron | NOAA | 44.28, -82.42 | 3.6m |
| C45149 | Southern Lake Huron | Environment Canada | 43.63, -82.40 | 5.0m |
| 45209 | Lakeport | NOAA | 42.99, -82.50 | 3.0m |

## Output

### Visualization Panels

Each buoy generates an 8-panel comparison chart:

**A. Time Series** - Observed vs. model wind speed over time (shows raw and corrected)
**B. Statistics Summary** - Comprehensive error metrics and metadata
**C. Error Distribution** - Histogram of model bias with standard deviations
**D. Speed Scatter Plot** - Observed vs. model with 1:1 line and regression
**E. Direction Error Distribution** - Circular difference histogram (if direction available)
**F. Direction Scatter Plot** - Observed vs. model direction with cardinal labels
**G. Diurnal Error Pattern** - 2D histogram of error by hour of day
**H. Error vs Wind Speed** - Identifies speed-dependent bias patterns

### Statistical Metrics

#### Wind Speed
- **Mean Bias** - Average model error (positive = model too high)
- **RMSE** - Root mean square error
- **MAE** - Mean absolute error
- **Correlation (R)** - Linear correlation coefficient
- **R²** - Coefficient of determination

#### Wind Direction (if available)
- **Circular Mean Bias** - Average directional error
- **Directional RMSE** - Accounts for 0°/360° wraparound
- **Mean Absolute Error** - Average magnitude of direction errors

### File Outputs

For each buoy:
- `hrrr_vs_buoy_{STATION}_2015plus.png` - High-res visualization (300 DPI)
- `hrrr_vs_buoy_{STATION}_data_2015plus.csv` - Matched observation/model pairs

## Technical Details

### Data Processing Pipeline

1. **Load Buoy Observations**
   - Read CSV from buoy-wind-analysis output
   - Filter to configured date range (default: 2015+)
   - Resample 10-minute observations to hourly averages
   - Use circular mean for wind direction

2. **Apply Height Correction**
   - Normalize buoy winds from station height to 10m
   - Choose method based on configuration
   - Track correction factors for validation

3. **Extract HRRR Model Data**
   - Open monthly GRIB files (or download via Herbie)
   - Find nearest grid point to buoy location
   - Extract U/V wind components at 10m
   - Rotate U/V from the model grid to true east/north (8-9° at these buoys)
   - Calculate speed and direction (degrees true)

4. **Compare and Analyze**
   - Match timestamps (inner join). Hours that are not in the HRRR files are skipped, never filled from a neighbouring hour
   - Calculate error metrics
   - Handle circular statistics for direction
   - Generate visualizations

### Hourly Resampling Rationale

Buoy data is typically reported every 10 minutes, while HRRR is hourly. Direct comparison would be:
- **Statistically invalid** - High-frequency observations vs. hourly averages
- **Artificially inflated errors** - Sub-hourly variability not captured by model

**Solution:** Resample buoy data to hourly averages using:
- **Simple mean** for wind speed
- **Circular mean** for wind direction (handles 0°/360° wraparound)

This provides an apples-to-apples comparison.

### Parallel Processing

For large datasets with monthly GRIB files:

```python
NUM_WORKERS = 8  # Configure based on CPU cores
```

Each month's file is opened once, and all hourly extractions for that month are processed in batch, significantly reducing I/O overhead.

### Memory Management

The script:
- Processes one buoy at a time
- Closes matplotlib figures after saving
- Uses context managers for GRIB file access
- Suppresses verbose xarray/cfgrib warnings

## Use Cases

### Model Validation
- Quantify HRRR accuracy for Lake Huron
- Identify seasonal or diurnal bias patterns
- Assess model performance across wind speed ranges

### Sailing Weather Planning
- Understand confidence levels for HRRR forecasts
- Identify systematic corrections to apply
- Determine when model is most/least reliable

### Research Applications
- Benchmark HRRR against observations
- Study lake-effect phenomena model performance
- Validate downscaling techniques

## Troubleshooting

### No Overlapping Data
**Issue:** "No overlapping timestamps between observations and model"

**Solutions:**
- Check that buoy CSV files contain data from START_DATE onwards
- Verify HRRR files cover the same time period
- Ensure time zones are consistent (script uses UTC)

### GRIB File Reading Errors
**Issue:** cfgrib or pygrib errors

**Solutions:**
- Install both: `pip install cfgrib pygrib`
- Update to latest versions
- Try `engine='cfgrib'` vs. direct pygrib approach
- Check GRIB file integrity

### Missing Wind Direction Data
**Issue:** Wind direction plots show "Data Not Available"

**Expected for:**
- Post-2019 Great Lakes buoys (cwind mode discontinued)
- Some buoy stations never report direction
- Periods with sensor failures

**The script handles this gracefully** - speed analysis continues without direction.

### Memory Issues with Large Datasets
**Solutions:**
- Reduce NUM_WORKERS
- Process fewer buoys at once (set some to False)
- Reduce date range with START_DATE

### Slow Performance
**Solutions:**
- Use local GRIB files instead of downloading
- Increase NUM_WORKERS (if RAM permits)
- Use monthly aggregated files (faster than hourly)

## Data Sources

- **NOAA HRRR Archive:** https://registry.opendata.aws/noaa-hrrr-pds/
- **Herbie Python Library:** https://github.com/blaylockbk/Herbie
- **NOAA NDBC Buoy Data:** https://www.ndbc.noaa.gov/
- **Environment Canada Marine Data:** https://www.meds-sdmm.dfo-mpo.gc.ca/

## Related Projects

- **buoy-wind-analysis** - Retrieves and analyzes historical buoy observations (prerequisite for this tool)
- **HRRR-B Archive** - AWS S3 bucket with full HRRR history

## Contributing

Contributions welcome! Potential improvements:
- Additional error metrics (skill scores, conditional bias)
- Support for other HRRR variables (temperature, waves)
- Web-based dashboard for results
- Automated report generation
- Ensemble model comparisons (HRRR vs. GFS vs. NAM)

## Performance Notes

### Typical Processing Times
- **Download mode (Herbie):** ~2-5 seconds per hour per buoy
- **Local monthly files:** ~0.1-0.2 seconds per hour per buoy
- **Full 10-year analysis (local):** ~15-30 minutes per buoy

### Recommended Workflow
1. Download monthly HRRR files once from AWS
2. Use local files for all subsequent analyses
3. Process multiple buoys in a single run

## License

[Please specify license - MIT, Apache 2.0, GPL, etc.]

## Acknowledgments

- NOAA National Centers for Environmental Prediction (NCEP) for HRRR model
- Brian Blaylock for the Herbie Python library
- NOAA NDBC for maintaining buoy observation network
- Environment Canada for Canadian buoy data

## Author

J. Rehm

## Version History

- **v2026-11-29** - Observation hours missing from the HRRR files are skipped instead of being compared with a neighbouring hour. Runs on pandas 3. Default HRRR folder is `~/Claude/data/HRRR`
- **v2026-11-29** - Model wind direction is now relative to true north. Earlier versions used HRRR's grid-relative components and read 8-9° low at the Lake Huron buoys: re-run to replace earlier direction results. Speeds are unaffected
- **v2024-11-16** - Multi-buoy version with parallel processing and monthly file support
- **v2024** - Initial single-buoy comparison tool
