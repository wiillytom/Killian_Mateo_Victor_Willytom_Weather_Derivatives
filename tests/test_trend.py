"""Trend detection and the two trend treatments, on synthetic data with a known trend."""

import numpy as np
import pandas as pd
import pytest

from weather_derivatives.trend import (
    decimal_year,
    detrend,
    fit_linear_trend,
    fit_seasonal_trend,
    trend_adjusted_strikes,
)

SLOPE = 0.06  # °C per year


def _synthetic(seed: int = 0, slope: float = SLOPE, phi: float = 0.8) -> pd.Series:
    """Daily temperature: seasonal cycle + linear trend + AR(1) noise, 2015-2025."""
    idx = pd.date_range("2015-01-01", "2025-12-31", freq="D")
    t = decimal_year(idx)
    rng = np.random.default_rng(seed)
    noise = np.zeros(len(idx))
    shocks = rng.normal(0, 2.0, len(idx))
    for i in range(1, len(idx)):
        noise[i] = phi * noise[i - 1] + shocks[i]
    values = 12 - 7 * np.cos(2 * np.pi * (t - 0.05)) + slope * (t - 2020) + noise
    return pd.Series(values, index=idx, name="T")


def test_decimal_year():
    t = decimal_year(pd.DatetimeIndex(["2021-01-01", "2021-12-31", "2024-12-31"]))
    assert t == pytest.approx([2021 + 0.5 / 365, 2022 - 0.5 / 365, 2025 - 0.5 / 366])


def test_seasonal_trend_recovers_slope_and_hac_widens_errors():
    s = _synthetic()
    hac = fit_seasonal_trend(s)
    ols = fit_seasonal_trend(s, hac_lags=0)
    lo, hi = hac.conf_int()
    assert lo < SLOPE < hi
    assert hac.slope == ols.slope
    assert hac.stderr > 2 * ols.stderr  # autocorrelated noise: OLS errors far too small


def test_no_trend_is_usually_not_significant():
    pvalues = [fit_seasonal_trend(_synthetic(seed, slope=0.0)).pvalue for seed in range(20)]
    assert np.mean(np.array(pvalues) < 0.05) <= 0.2  # about 5 % false positives, with slack


def test_linear_trend_exact_line():
    s = pd.Series([1.0 + 0.5 * (y - 2015) for y in range(2015, 2025)], index=range(2015, 2025))
    fit = fit_linear_trend(s)
    assert fit.slope == pytest.approx(0.5)
    assert fit.value_at(2015) == pytest.approx(1.0)


def test_strike_adjustment_equals_shifting_the_index():
    rng = np.random.default_rng(1)
    years = range(2015, 2025)
    index = pd.Series(30 - 0.8 * (np.arange(10)) + rng.normal(0, 4, 10), index=years)
    fit = fit_linear_trend(index)
    strikes = trend_adjusted_strikes(30.0, index, target_year=2025, fit=fit)
    shifted = index + fit.slope * (2025 - np.array(years))
    np.testing.assert_allclose(np.maximum(index - strikes, 0), np.maximum(shifted - 30.0, 0))
    assert strikes.loc[2015] > 30.0  # downward index trend: old years get a higher strike


def test_detrend_moves_level_not_weather():
    s = _synthetic()
    fit = fit_seasonal_trend(s)
    d = detrend(s, fit, target_year=2025)
    assert (d.loc["2025"] == s.loc["2025"]).all()  # target year untouched
    assert (d.loc["2015"] - s.loc["2015"]).round(12).nunique() == 1  # same shift for every day of a year
    np.testing.assert_allclose(d.diff().loc["2015-02"], s.diff().loc["2015-02"])  # day-to-day weather kept
    # Whole-year shifts leave only the trend inside each year (~b over 12 months): under 1 % of the slope.
    assert abs(fit_seasonal_trend(d).slope) < 0.01 * abs(fit.slope)


def test_implied_slope_on_linear_index_equals_temperature_slope():
    from weather_derivatives.trend import implied_index_slope

    s = _synthetic()
    fit = fit_seasonal_trend(s)
    q1_mean = lambda t: t[t.index.month <= 3].groupby(t[t.index.month <= 3].index.year).mean()
    assert implied_index_slope(s, fit, q1_mean) == pytest.approx(fit.slope)  # dI/dT = 1 for a mean
    # With that slope, acting on the strike gives exactly the same payoffs as detrending.
    I = q1_mean(s)
    strikes = trend_adjusted_strikes(6.0, I, 2025, slope=implied_index_slope(s, fit, q1_mean))
    detrended = q1_mean(detrend(s, fit, 2025))
    np.testing.assert_allclose(np.maximum(I - strikes, 0), np.maximum(detrended - 6.0, 0))


def test_implied_slope_of_cold_day_count_is_negative_under_warming():
    from weather_derivatives.pricing import hdd, period_index
    from weather_derivatives.trend import implied_index_slope

    s = _synthetic()
    b = implied_index_slope(s, fit_seasonal_trend(s), lambda t: period_index(hdd(t)))
    assert b < 0


def test_strikes_reject_fit_and_slope_together():
    I = pd.Series([30.0, 31.0, 29.0], index=[2015, 2016, 2017])
    with pytest.raises(ValueError):
        trend_adjusted_strikes(30.0, I, 2025, fit=fit_linear_trend(I), slope=-1.0)
