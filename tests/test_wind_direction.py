"""HRRR U/V are grid-relative: check that model directions come out relative to true north."""
import types

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import hrrr_model_comparison as cmp

xr = pytest.importorskip("xarray")

BUOY_LON = -82.42          # 45008
GRID_LON = 277.58          # the same longitude as cfgrib reports it (0..360)


def test_rotation_matches_bearings_measured_with_wgrib2():
    # grid north measured on a Great Lakes crop with `wgrib2 -ijlat`
    for lon, measured in ((-87.6, 6.2), (-83.9, 8.5), (-81.7, 9.8)):
        assert cmp.grid_rotation_deg(lon) == pytest.approx(measured, abs=0.1)
        assert cmp.grid_rotation_deg(lon + 360) == pytest.approx(cmp.grid_rotation_deg(lon))
    assert cmp.grid_rotation_deg(-97.5) == 0


@pytest.mark.parametrize("u, v, from_grid", [(0, -5, 0), (-5, 0, 90), (0, 5, 180), (5, 0, 270)])
@pytest.mark.parametrize("lon", [BUOY_LON, GRID_LON, -97.5, -122.4])
def test_speed_unchanged_and_direction_turned(u, v, from_grid, lon):
    speed, direction = cmp.model_wind(u, v, lon)
    assert speed == pytest.approx(5.0)
    error = (direction - from_grid - cmp.grid_rotation_deg(lon) + 180) % 360 - 180
    assert error == pytest.approx(0, abs=1e-9)


def monthly_file():
    """A two-hour file with a wind from grid north at every point."""
    lat = np.array([[44.28, 44.28], [44.31, 44.31]])
    lon = np.array([[GRID_LON, GRID_LON + 0.04]] * 2)
    dims = ("time", "y", "x")
    return xr.Dataset(
        {"u10": (dims, np.zeros((2, 2, 2))), "v10": (dims, np.full((2, 2, 2), -5.0))},
        coords={"time": pd.date_range("2024-07-11", periods=2, freq="h"),
                "latitude": (("y", "x"), lat), "longitude": (("y", "x"), lon)})


def test_comparison_reports_true_direction(tmp_path, monkeypatch):
    """The path the script runs: buoy CSV in, matched CSV out."""
    (tmp_path / "obs").mkdir()
    (tmp_path / "hrrr").mkdir()
    (tmp_path / "hrrr" / "hrrr_2024_07.grib2").touch()
    pd.DataFrame({"WDIR": [0.0, 0.0], "WSPD": [9.7, 9.7]},
                 index=pd.date_range("2024-07-11", periods=2, freq="h")
                 ).to_csv(tmp_path / "obs" / "lake_huron_45008_data.csv")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cmp, "LOCAL_HRRR_DIR", str(tmp_path / "hrrr"))
    monkeypatch.setattr(cmp, "create_comparison_plots", lambda *args: plt.figure(figsize=(1, 1)))
    monkeypatch.setattr(xr, "open_dataset", lambda *args, **kwargs: monthly_file())

    assert cmp.process_single_buoy("45008", obs_csv_dir="obs")
    out = pd.read_csv(tmp_path / "hrrr_comparison_output" / "hrrr_vs_buoy_45008_data_2015plus.csv")
    expected = cmp.grid_rotation_deg(BUOY_LON)
    assert np.allclose(out["model_wdir_deg"], expected)
    assert np.allclose(out["wdir_diff_deg"], expected)
    assert np.allclose(out["model_wspd_kts"], 5 * 1.944)


@pytest.mark.parametrize("path", ["local", "download"])
def test_single_time_extraction_reports_true_direction(tmp_path, monkeypatch, path):
    (tmp_path / "hrrr_2024_07.grib2").touch()
    monkeypatch.setattr(cmp, "LOCAL_HRRR_DIR", str(tmp_path))
    monkeypatch.setattr(cmp, "USE_LOCAL_FILES", path == "local")
    if path == "local":
        monkeypatch.setattr(xr, "open_dataset", lambda *args, **kwargs: monthly_file())
    else:
        point = monthly_file().isel(time=0, y=0, x=0)
        grid = types.SimpleNamespace(sel=lambda **kwargs: point)
        monkeypatch.setattr(cmp, "Herbie", lambda *args, **kwargs: types.SimpleNamespace(
            xarray=lambda search: grid), raising=False)

    result = cmp.download_hrrr_data(pd.Timestamp("2024-07-11"), 44.28, BUOY_LON)
    assert result["model_wdir_deg"] == pytest.approx(cmp.grid_rotation_deg(BUOY_LON))
    assert result["model_wspd_kts"] == pytest.approx(5 * 1.944)
