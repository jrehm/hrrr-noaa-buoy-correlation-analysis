# HRRR-Buoy Correlation Analysis - Claude Context

Validates HRRR weather model wind forecasts against NOAA/Canadian buoy observations on Lake Huron. Produces statistical comparisons and 8-panel diagnostic visualizations.

## Project State

**Status**: Stable, single-script tool  
**Stack**: Python 3.7+, Pandas, Matplotlib, Seaborn, xarray/cfgrib

This is a focused utility—one main script. No reorganization needed.

## Purpose

Quantifies HRRR model accuracy for sailing weather planning:
- How much should I trust HRRR forecasts for the Mac race?
- Are there systematic biases I should correct for?
- When is the model most/least reliable?

## Architecture

```
Buoy CSVs (from buoy-wind-analysis) → Load & resample to hourly
                                              ↓
HRRR GRIB files (local, monthly) → Extract nearest grid point
                                              ↓
                                    Match timestamps, compute errors
                                              ↓
                                    8-panel visualization + CSV export
```

## Key Design Decisions

### Hourly resampling of buoy data
Buoys report every 10 minutes, HRRR is hourly. Direct comparison would inflate errors artificially. Solution: resample buoy data to hourly means (circular mean for direction).

### Height normalization
Buoy anemometers vary (3-30m), HRRR is at 10m standard. Three correction methods:
- `hybrid` (recommended): log profile for light winds, power law for strong
- `power_law`: simple, good for strong winds
- `logarithmic`: full log profile, good for light winds

### Local GRIB files only
The script reads monthly files and downloads nothing. Fetch them with `hrrr-data-retrieval`.

## Data Source Quirks

### Buoy observations
- Requires CSV output from `buoy-wind-analysis` project
- Wind direction data discontinued on Great Lakes buoys post-2019 (cwind mode)
- SRLM4 (Spectacle Reef) has 30m anemometer on lighthouse—needs significant height correction
- Take buoy positions from NDBC's station table (`BUOY_LOCATIONS`). Until 2026-11-29 three were wrong, and 45209's was on land
- 45209 wind direction in 2024 looks offset by about 45° from 2023, judged against 45008 and the buoy's own wave direction. Cause unknown: treat its 2024 direction with caution

### HRRR GRIB files
- Wind components are UGRD/VGRD at 10m above ground
- Files are read with cfgrib
- The archive has gaps (2014-2018). `select_hour()` returns only the exact hour; never select the nearest one
- U/V are grid-relative (Lambert grid): grid north is 8-9° east of true north at these buoys. Get speed and direction through `model_wind()`, never `arctan2` on the raw components
- Monthly aggregated files from `hrrr-data-retrieval` project

## Lake Huron Buoys

| Station | Location | Anemometer Height |
|---------|----------|-------------------|
| SRLM4 | Spectacle Reef (lighthouse) | 30.0m |
| 45003 | North Lake Huron | 3.6m |
| 45008 | South Lake Huron | 3.6m |
| C45149 | Southern (Canadian) | 5.0m |
| 45209 | Lakeport | 3.0m |

## Configuration

Edit constants near top of script:

```python
# Enable/disable buoys
BUOYS_TO_PROCESS = {
    'SRLM4': True,
    '45003': True,
    ...
}

# HRRR data source
LOCAL_HRRR_DIR = os.path.expanduser('~/Claude/data/HRRR')
FILE_NAME_PATTERN = 'hrrr_{YYYY}_{MM}.grib2'

# Height correction
HEIGHT_CORRECTION_METHOD = 'hybrid'

# Processing
START_DATE = '2015-01-01'
```

## Common Tasks

### Run the tests
```bash
python -m pytest -q    # needs pytest
```

### Run analysis for all enabled buoys
```bash
python hrrr_model_comparison.py
```

### Add a new buoy station
1. Add to `BUOYS_TO_PROCESS` dict
2. Add anemometer height to `ANEMOMETER_HEIGHTS` dict
3. Ensure buoy CSV exists in expected location

### Change height correction method
Edit `HEIGHT_CORRECTION_METHOD`:
- `'hybrid'` - best overall
- `'power_law'` - for strong wind analysis
- `'logarithmic'` - for light wind analysis
- `'none'` - if data already normalized

## Output

For each buoy in `./hrrr_comparison_output/`:
- `hrrr_vs_buoy_{STATION}_2015plus.png` - 8-panel visualization
- `hrrr_vs_buoy_{STATION}_data_2015plus.csv` - matched data pairs

### 8-Panel Chart Contents
A. Time series (observed vs model)
B. Statistics summary
C. Speed error distribution
D. Speed scatter with regression
E. Direction error distribution
F. Direction scatter
G. Diurnal error pattern (2D histogram)
H. Error vs wind speed

## Known Limitations

- Wind direction analysis limited post-2019 (buoy data discontinued)
- Single nearest grid point extraction (no interpolation)
- Height correction assumes neutral stability
- No wave or temperature comparison yet

## Related Projects

- `buoy-wind-analysis/` - Retrieves buoy CSVs (prerequisite)
- `hrrr-data-retrieval/` - Downloads monthly HRRR GRIB files

## Typical Findings

From Lake Huron analysis:
- HRRR tends to underestimate strong winds (>15 kts)
- Model performs best in afternoon (convective mixing captured)
- Spectacle Reef shows largest errors due to height correction uncertainty
- Direction (July 11-23, 2015-2024, hours with at least 6 kt observed): mean absolute error 17-18° at 45003 and 45008, 22-23° at C45149 and SRLM4, 32° at 45209
- Mean direction bias (model minus buoy, same hours) is within about 6° except at 45209 (-13°), where 2023 gives +10° and 2024 gives -39°
