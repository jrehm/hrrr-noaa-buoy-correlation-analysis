"""Only the exact HRRR hour may be compared with an observation."""
import sys
import types
from datetime import datetime

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import hrrr_model_comparison as cmp

xr = pytest.importorskip("xarray")

HOURS = pd.date_range("2024-07-11", periods=4, freq="h")


def monthly_file(hours, u=0.0):
    """Wind speed in m/s equals the hour of day plus one, so a substituted hour is visible."""
    dims = ("time", "y", "x")
    speed = np.array([h.hour + 1.0 for h in hours])[:, None, None] * np.ones((1, 2, 2))
    return xr.Dataset(
        {"u10": (dims, np.full_like(speed, u)), "v10": (dims, -speed)},
        coords={"time": hours,
                "latitude": (("y", "x"), np.array([[44.28, 44.28], [44.31, 44.31]])),
                "longitude": (("y", "x"), np.array([[277.58, 277.62]] * 2))})


def run_buoy(tmp_path, monkeypatch, dataset):
    (tmp_path / "obs").mkdir()
    (tmp_path / "hrrr").mkdir()
    (tmp_path / "hrrr" / "hrrr_2024_07.grib2").touch()
    # 10-minute observations covering the four hours
    index = pd.date_range(HOURS[0], periods=24, freq="10min")
    pd.DataFrame({"WDIR": 10.0, "WSPD": 8.0}, index=index
                 ).to_csv(tmp_path / "obs" / "lake_huron_45008_data.csv")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cmp, "LOCAL_HRRR_DIR", str(tmp_path / "hrrr"))
    monkeypatch.setattr(cmp, "create_comparison_plots", lambda *args: plt.figure(figsize=(1, 1)))
    monkeypatch.setattr(xr, "open_dataset", lambda *args, **kwargs: dataset)
    assert cmp.process_single_buoy("45008", obs_csv_dir="obs")
    return pd.read_csv(tmp_path / "hrrr_comparison_output" / "hrrr_vs_buoy_45008_data_2015plus.csv",
                       index_col=0, parse_dates=True)


def test_complete_file_matches_every_hour(tmp_path, monkeypatch):
    out = run_buoy(tmp_path, monkeypatch, monthly_file(HOURS))
    assert list(out.index) == list(HOURS)
    assert np.allclose(out["model_wspd_kts"], np.arange(1, 5) * 1.944)


def test_missing_hour_is_skipped_not_substituted(tmp_path, monkeypatch, capsys):
    out = run_buoy(tmp_path, monkeypatch, monthly_file(HOURS.delete([1, 3])))
    assert list(out.index) == [HOURS[0], HOURS[2]]
    assert np.allclose(out["model_wspd_kts"], np.array([1, 3]) * 1.944)
    assert "Skipped 2 observation hours" in capsys.readouterr().out


def test_hour_without_values_is_skipped(tmp_path, monkeypatch):
    dataset = monthly_file(HOURS)
    dataset["u10"][2] = np.nan
    out = run_buoy(tmp_path, monkeypatch, dataset)
    assert list(out.index) == list(HOURS.delete(2))


def test_single_time_extraction_skips_a_missing_hour(tmp_path, monkeypatch):
    (tmp_path / "hrrr_2024_07.grib2").touch()
    monkeypatch.setattr(cmp, "LOCAL_HRRR_DIR", str(tmp_path))
    monkeypatch.setattr(xr, "open_dataset", lambda *args, **kwargs: monthly_file(HOURS.delete(1)))
    assert cmp.download_hrrr_data(HOURS[1], 44.28, -82.42) is None
    assert cmp.download_hrrr_data(HOURS[2], 44.28, -82.42)["model_wspd_kts"] == pytest.approx(3 * 1.944)


def test_single_hour_file(tmp_path):
    only = monthly_file(HOURS[:1]).isel(time=0)
    assert cmp.select_hour(only, HOURS[0]) is only
    assert cmp.select_hour(only, HOURS[1]) is None


def test_time_within_an_hour_uses_that_hour(tmp_path, monkeypatch):
    (tmp_path / "hrrr_2024_07.grib2").touch()
    monkeypatch.setattr(cmp, "LOCAL_HRRR_DIR", str(tmp_path))
    monkeypatch.setattr(xr, "open_dataset", lambda *args, **kwargs: monthly_file(HOURS))
    result = cmp.download_hrrr_data(HOURS[1] + pd.Timedelta("40min"), 44.28, -82.42)
    assert result["model_wspd_kts"] == pytest.approx(2 * 1.944)


class Message:
    """Stands in for a pygrib 10 m wind message."""
    level, typeOfLevel = 10, "heightAboveGround"

    def __init__(self, component, hour, value):
        self.component, self.validDate, self.value = component, datetime(2024, 7, 11, hour), value

    def __str__(self):
        return f"{self.component} component of wind"

    def data(self):
        lats = np.array([[44.28, 44.28], [44.31, 44.31]])
        lons = np.array([[277.58, 277.62]] * 2)
        return np.full((2, 2), self.value), lats, lons


class Messages(list):
    def close(self):
        pass


@pytest.mark.parametrize("hour, speed", [(2, 3.0), (1, None)])
def test_pygrib_fallback_uses_only_the_requested_hour(tmp_path, monkeypatch, hour, speed):
    (tmp_path / "hrrr_2024_07.grib2").touch()
    monkeypatch.setattr(cmp, "LOCAL_HRRR_DIR", str(tmp_path))

    def no_cfgrib(*args, **kwargs):
        raise ValueError("cfgrib unavailable")

    monkeypatch.setattr(xr, "open_dataset", no_cfgrib)
    messages = Messages(Message(c, h, v) for h in (0, 2, 3)
                        for c, v in (("U", 0.0), ("V", -(h + 1.0))))
    monkeypatch.setitem(sys.modules, "pygrib", types.SimpleNamespace(open=lambda path: messages))

    result = cmp.download_hrrr_data(datetime(2024, 7, 11, hour), 44.28, -82.42)
    if speed is None:
        assert result is None
    else:
        assert result["model_wspd_kts"] == pytest.approx(speed * 1.944)
        assert result["model_wdir_deg"] == pytest.approx(cmp.grid_rotation_deg(-82.42))
