"""Question 4 checks. These tests do not contact Open-Meteo."""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from weather_derivatives import DataSource
from weather_derivatives.data.stations import load_wind_stations
from weather_derivatives.pricing import hdd, period_index
from weather_derivatives.products import vanilla_weather_derivatives
from weather_derivatives.trend import detrend, fit_seasonal_trend


@pytest.fixture
def book():
    return vanilla_weather_derivatives({"Paris": [2.35, 48.86]}, NY=10, target_year=2025)


@pytest.fixture
def counts():
    # Saved output of Question 2(d)(i), unadjusted Q1 cold days.
    return pd.Series([42, 29, 30, 37, 30, 15, 32, 29, 34, 15], index=range(2015, 2025))


@pytest.mark.parametrize("strike, expected, adjusted", [(30, 3318, 172), (35, 1347, 0)])
def test_question_2_prices_and_holdout(book, counts, strike, expected, adjusted):
    counts.loc[2025] = 36  # The realized year must never enter its own premium.
    result = book.price_call(counts, strike, 1_000)
    assert result.burn.n == 10 and result.burn.k == 0.2
    assert 2025 not in result.details.index
    assert round(result.price) == expected
    assert round(book.price_call(counts, strike, 1_000, trend="strike").price) == adjusted


def test_fixed_put_custom_loading():
    v = vanilla_weather_derivatives({"Paris": [2, 48]}, 3, 0.5, target_year=2025)
    p = v.price_put(pd.Series([9, 10, 11], index=v.years), strike=11, notional=10)
    assert p.details.payoff.tolist() == [20, 10, 0]
    assert p.price == pytest.approx(15)


@pytest.mark.parametrize("kind, strike", [("put", 105), ("call", 113)])
def test_three_out_of_ten(book, kind, strike):
    sample = pd.Series([110, 108, 116, 100, 102, 112, 106, 104, 118, 114], index=book.years)
    result = book.price_optimized(kind, sample, 0.3, 500_000)
    assert result.strike == strike
    assert result.hit_rate == 0.30
    assert (result.details.payoff > 0).sum() == 3
    assert result.price == pytest.approx(450_000 + .2 * np.std(result.details.payoff, ddof=1))


def test_question_3_wind_put():
    wind = vanilla_weather_derivatives.from_wind_stations(NY=10, target_year=2026)
    # Annual wind-day counts reported in Question 3(c), 2016 through 2025.
    days = pd.Series([45, 52, 54, 64, 80, 54, 55, 72, 54, 29], index=wind.years)
    put = wind.price_optimized("put", days, 0.30, 500_000, strike_rule="boundary")
    assert put.strike == 54 and put.hit_rate == 0.30
    payouts = put.details["payoff"]
    assert payouts[payouts > 0].to_dict() == {2016: 4_500_000, 2017: 1_000_000, 2025: 12_500_000}
    assert round(put.price, 2) == 2_603_049.74
    midpoint = wind.price_optimized("put", days, 0.30, 500_000)
    assert midpoint.strike == 53 and midpoint.hit_rate == put.hit_rate
    assert round(midpoint.price, 2) == 2_418_909.76


def test_boundary_call_and_invalid_rule(book, counts):
    call = book.price_optimized("call", counts, 0.30, 1_000, strike_rule="boundary")
    assert call.strike == 32 and call.hit_rate == 0.30
    with pytest.raises(ValueError, match="strike_rule"):
        book.price_optimized("call", counts, 0.30, 1_000, strike_rule="unknown")


def test_rate_applies_after_strike_adjustment(book, counts):
    result = book.price_optimized("put", counts, 0.3, 1_000, trend="strike")
    assert result.hit_rate == 0.3
    assert result.details.strike.nunique() == 10
    fixed = book.price_put(counts, result.strike, 1_000, trend="strike")
    pd.testing.assert_frame_equal(fixed.details, result.details)


def test_infeasible_target_rates(book, counts):
    with pytest.raises(ValueError, match="Tied"):
        book.price_optimized("put", counts, 0.3, 1_000)  # 3rd and 4th are both 29
    with pytest.raises(ValueError, match="whole number"):
        book.price_optimized("call", counts, 0.25, 1_000)


def test_underlying_adjustment_happens_before_threshold(book):
    dates = pd.date_range("2015-01-01", "2025-12-31")
    rng = np.random.default_rng(42)
    T = pd.Series(4 + 0.22 * (dates.year - 2015) + rng.normal(size=len(dates)), index=dates)
    T.loc["2025"] = -50  # Must not affect the fit.

    def q1_hdd(t):
        return period_index(hdd(t))

    raw = T.loc["2015":"2024"]
    fit = fit_seasonal_trend(raw)
    assert book.assess_trend(T).slope == pytest.approx(fit.slope)
    assert book.assess_trend(T).is_significant()
    expected = q1_hdd(detrend(raw, fit, 2025))
    result = book.price_call(T, 30, 1_000, index_fn=q1_hdd, trend="underlying")
    np.testing.assert_array_equal(result.details["index"], expected)
    assert (result.details["strike"] == 30).all()
    assert not np.array_equal(expected, q1_hdd(raw))


def test_incomplete_or_wrong_input(book, counts):
    with pytest.raises(ValueError, match="Incomplete"):
        book.price_put(counts.iloc[1:], 30, 1_000)
    with pytest.raises(ValueError, match="daily weather"):
        book.price_call(counts, 30, 1_000, trend="underlying")
    with pytest.raises(ValueError, match="Incomplete"):
        dates = pd.date_range("2015-01-01", "2024-12-31").delete(100)
        book.assess_trend(pd.Series(1.0, index=dates))


def test_project_station_weights():
    gas = vanilla_weather_derivatives.from_gas_stations(target_year=2025)
    wind = vanilla_weather_derivatives.from_wind_stations(target_year=2026)
    assert len(gas.locations) == 35 and len(wind.locations) == 10
    assert wind.weights.sum() == pytest.approx(100)
    pd.testing.assert_series_equal(wind.weights, load_wind_stations().set_index("name")["ratio"])
    assert wind.weights["LILLE-LESQUIN"] == 21.5
    assert gas.locations["LILLE-LESQUIN"] == wind.locations["LILLE-LESQUIN"]


@pytest.mark.parametrize("var, start_hour", [("temperature_2m", 6), ("wind_speed_100m", 0)])
def test_weight_hourly_then_aggregate(var, start_hour):
    # Only replace HTTP. Use the actual parser, timezone logic, weights and day grouping.
    session = Mock()
    source = DataSource(session=session, cache=False)
    v = vanilla_weather_derivatives({"A": [2, 48], "B": [3, 49]}, NY=2, target_year=2025,
                                    weights={"B": 75, "A": 25}, source=source)
    hours = pd.date_range("2022-12-31", "2025-01-01 23:00", freq="h", tz="UTC")
    times = hours.as_unit("s").asi8
    ramp = np.arange(len(hours), dtype=float)
    session.get.return_value.status_code = 200
    session.get.return_value.json.return_value = [
        {"hourly": {"time": times, var: ramp}}, {"hourly": {"time": times, var: ramp + 4}},
    ]
    daily = v.get_index(var)
    assert len(daily) == 731
    assert session.get.call_args.kwargs["params"]["hourly"] == var
    # Paris is UTC+1 on 1 January. A 75% weight on B adds 3.
    assert daily.iloc[0] == pytest.approx(23 + start_hour + 11.5 + 3)
