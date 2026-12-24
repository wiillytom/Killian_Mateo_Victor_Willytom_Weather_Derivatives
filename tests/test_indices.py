"""Weighted index: values, NaN handling, and gas-day aggregation of the result."""

import numpy as np
import pandas as pd
import pytest

from weather_derivatives import MarketDataContainer
from weather_derivatives.data.indices import weighted_index

LOCS = {"A": [2.0, 48.0], "B": [4.0, 46.0]}


def _hourly(a: np.ndarray, b: np.ndarray, start: str = "2024-01-09 23:00") -> MarketDataContainer:
    idx = pd.date_range(start, periods=len(a), freq="h", tz="UTC")
    cols = pd.MultiIndex.from_tuples([("A", "temperature_2m", "best_match"), ("B", "temperature_2m", "best_match")])
    return MarketDataContainer(pd.DataFrame(np.c_[a, b], index=idx, columns=cols), LOCS)


def test_weighted_values_and_label():
    c = _hourly(np.full(48, 10.0), np.full(48, 2.0))
    idx = weighted_index(c, {"A": 75.0, "B": 25.0}, name="France")
    assert idx.location_names == ["France"]
    assert np.allclose(idx.series().values, 0.75 * 10 + 0.25 * 2)
    loc = idx.locations["France"]
    assert (loc.lon, loc.lat) == pytest.approx((2.5, 47.5))  # weighted centroid


def test_missing_station_hour_gives_nan():
    b = np.full(48, 2.0)
    b[5] = np.nan
    s = weighted_index(_hourly(np.full(48, 10.0), b), {"A": 1, "B": 1}).series()
    assert s.isna().sum() == 1


def test_gasday_of_index_equals_index_of_gasdays():
    rng = np.random.default_rng(0)
    c = _hourly(rng.normal(5, 3, 24 * 6), rng.normal(8, 3, 24 * 6))
    w = {"A": 3.0, "B": 1.0}
    left = weighted_index(c, w).aggregate("gasday").series()
    right = c.aggregate("gasday").weighted_average(w)
    pd.testing.assert_series_equal(left, right, check_names=False)
