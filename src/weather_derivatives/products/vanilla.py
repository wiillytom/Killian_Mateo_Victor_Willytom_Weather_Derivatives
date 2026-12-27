"""Question 4. Reuse the project's weather, trend and burn-analysis functions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Callable

import numpy as np
import pandas as pd

from ..data import Aggregation, DataSource, MeteoVariable
from ..data.indices import weighted_index
from ..data.stations import (
    GAS_STATIONS_FILE,
    WIND_STATIONS_FILE,
    load_gas_stations,
    load_wind_stations,
)
from ..domain.location import as_locations
from ..pricing import BurnPrice, burn_price, call_payoff, put_payoff
from ..trend import TrendFit, detrend, fit_linear_trend, fit_seasonal_trend, trend_adjusted_strikes

IndexFunction = Callable[[pd.Series], pd.Series]


@dataclass(frozen=True)
class PricingResult:
    """The contract strike, a row per historical year and the burn calculation."""

    strike: float
    details: pd.DataFrame
    burn: BurnPrice

    @property
    def price(self) -> float:
        return self.burn.price

    @property
    def hit_rate(self) -> float:
        return float((self.details["payoff"] > 0).mean())


def _solve_strike(values: pd.Series, kind: str, rate: float, strike_rule: str) -> float:
    """Split the ordered sample into paying and non-paying years."""
    if strike_rule not in ("midpoint", "boundary"):
        raise ValueError("Choose 'midpoint' or 'boundary' for strike_rule.")
    n = len(values)
    if not 0 < rate < 1:
        raise ValueError("Choose a target hit rate strictly between 0 and 1.")
    hits = round(rate * n)
    if abs(rate * n - hits) > 1e-10 or not 0 < hits < n:
        raise ValueError(f"{rate:.2%} does not give a whole number of paying years out of {n}.")

    # A put pays on the lowest observations, a call on the highest.
    ordered = np.sort(values.to_numpy())
    split = hits if kind == "put" else n - hits
    low, high = ordered[split - 1], ordered[split]
    if low == high:
        raise ValueError(f"Tied values at {low:g} make exactly {hits} paying years impossible.")
    if strike_rule == "boundary":
        # A value exactly at the strike pays zero. Question 3 uses this rule for the put.
        return float(high if kind == "put" else low)
    return float((low + high) / 2)


class vanilla_weather_derivatives:
    """Price a contract using NY complete years immediately before target_year.

    The locations dictionary uses {name: [longitude, latitude]}. Supply weights
    by station name or use a station constructor to read the project ratios.
    Equal weights apply to a plain dictionary when no weights are provided.
    """

    def __init__(self, locations, NY: int = 10, vol_factor: float = 0.2, *,
                 target_year: int | None = None, weights=None, source: DataSource | None = None):
        if not isinstance(NY, int) or NY < 2:
            raise ValueError("Burn analysis needs at least two years.")
        if not np.isfinite(vol_factor) or vol_factor < 0:
            raise ValueError("vol_factor must be finite and non-negative.")
        self.locations = as_locations(locations)
        self.NY = NY
        self.__vol_factor = float(vol_factor)
        self.target_year = date.today().year if target_year is None else target_year
        self._source = DataSource() if source is None else source

        if weights is None:
            weights = dict.fromkeys(self.locations, 1.0)
        w = pd.Series(weights, dtype="float64")
        if not w.index.is_unique or set(w.index) != set(self.locations):
            raise ValueError("Supply exactly one weight per station name.")
        if not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
            raise ValueError("Use finite, non-negative weights with a positive sum.")
        self.weights = w

    @classmethod
    def from_gas_stations(cls, path=GAS_STATIONS_FILE, **kwargs):
        stations = load_gas_stations(path)
        return cls(stations, weights=stations.set_index("name")["ratio"], **kwargs)

    @classmethod
    def from_wind_stations(cls, path=WIND_STATIONS_FILE, *, coordinates=GAS_STATIONS_FILE, **kwargs):
        """Use the wind stations and generation shares from Question 3."""
        stations = load_wind_stations(path, coordinates_path=coordinates)
        return cls(stations, weights=stations.set_index("name")["ratio"], **kwargs)

    @property
    def years(self) -> range:
        return range(self.target_year - self.NY, self.target_year)

    def get_index(self, variable: str, *, aggregate: str | None = None, model="best_match") -> pd.Series:
        """Weight hourly observations first, then aggregate in Europe/Paris time."""
        var = MeteoVariable.parse(variable)
        if aggregate is None:
            aggregate = "gasday" if var == MeteoVariable.TEMPERATURE_2M else "d24"
        if Aggregation.parse(aggregate) == Aggregation.HOURLY:
            raise ValueError("Choose gasday or d24 for a daily index.")
        hourly = self._source.query(self.locations, f"{self.years[0]}-01-01", f"{self.years[-1]}-12-31",
                                    variables=var, models=model)
        daily = weighted_index(hourly, self.weights).aggregate(aggregate).series()
        return self._history(daily)

    def _history(self, values: pd.Series) -> pd.Series:
        """Exclude the contract year and catch gaps before they change the counts."""
        if not isinstance(values, pd.Series) or not values.index.is_unique:
            raise ValueError("Supply a Series with one value per date or per integer year.")
        if isinstance(values.index, pd.DatetimeIndex):
            expected = pd.date_range(f"{self.years[0]}-01-01", f"{self.years[-1]}-12-31")
            if values.index.tz is not None or not values.index.equals(values.index.normalize()):
                raise ValueError("Use daily local dates after d24 or gasday aggregation.")
        else:
            expected = pd.Index(self.years, name="year")
        history = values.reindex(expected).astype("float64")
        if not np.isfinite(history).all():
            raise ValueError(f"Incomplete history for {self.years[0]}–{self.years[-1]}. Check dates and missing values.")
        return history

    def assess_trend(self, values: pd.Series) -> TrendFit:
        """Use fit.is_significant() and fit.per_decade to interpret the result."""
        history = self._history(values)
        if isinstance(history.index, pd.DatetimeIndex):
            return fit_seasonal_trend(history)
        return fit_linear_trend(history)

    def price_call(self, values: pd.Series, strike: float, notional: float, *,
                   trend="none", index_fn: IndexFunction | None = None) -> PricingResult:
        """Fixed-strike call. Pass yearly counts or daily weather with index_fn."""
        return self._price("call", values, notional, trend, index_fn, strike=strike)

    def price_put(self, values: pd.Series, strike: float, notional: float, *,
                  trend="none", index_fn: IndexFunction | None = None) -> PricingResult:
        """Fixed-strike put. The notional is the amount per index unit."""
        return self._price("put", values, notional, trend, index_fn, strike=strike)

    def price_optimized(self, kind: str, values: pd.Series, target_hit_rate: float, notional: float, *,
                        trend="none", index_fn: IndexFunction | None = None,
                        strike_rule: str = "midpoint") -> PricingResult:
        """Choose a strike giving the requested fraction of positive historical payoffs.

        "midpoint" takes the middle of the gap between paying and non-paying years.
        "boundary" takes the lowest non-paying count for a put (Question 3)
        or the highest non-paying count for a call.
        """
        return self._price(kind, values, notional, trend, index_fn,
                           rate=target_hit_rate, strike_rule=strike_rule)

    def _price(self, kind, values, notional, trend, index_fn, *, strike=None, rate=None,
               strike_rule="midpoint"):
        if kind not in ("call", "put"):
            raise ValueError("Choose 'call' or 'put'.")
        if trend not in ("none", "strike", "underlying"):
            raise ValueError("Choose 'none', 'strike' or 'underlying'.")
        if not np.isfinite(notional) or notional <= 0:
            raise ValueError("Use a positive, finite notional.")

        # 1. Adjust daily weather before applying a temperature or wind threshold.
        history = self._history(values)
        if isinstance(history.index, pd.DatetimeIndex):
            if index_fn is None:
                raise ValueError("Supply index_fn to turn daily weather into yearly values.")
            if trend == "underlying":
                history = detrend(history, fit_seasonal_trend(history), self.target_year)
            yearly = index_fn(history)
            if not isinstance(yearly, pd.Series) or isinstance(yearly.index, pd.DatetimeIndex):
                raise ValueError("index_fn must return a Series indexed by integer year.")
            yearly = self._history(yearly)
        else:
            if trend == "underlying" or index_fn is not None:
                raise ValueError("Use daily weather and index_fn for an underlying adjustment.")
            yearly = history

        # 2. A strike adjustment gives K_y = K + offset_y. Find the hit rate on
        #    I_y - offset_y so the chosen K also works after the adjustment.
        offsets = pd.Series(0.0, index=yearly.index)
        if trend == "strike":
            offsets = trend_adjusted_strikes(0.0, yearly, self.target_year)
        if rate is not None:
            strike = _solve_strike(yearly - offsets, kind, rate, strike_rule)
        if strike is None or not np.isfinite(strike):
            raise ValueError("Supply a finite strike or a target hit rate.")

        # 3. Both pricing methods use the very same payoff and burn functions.
        strikes = strike + offsets
        payoff_fn = call_payoff if kind == "call" else put_payoff
        payoffs = payoff_fn(yearly, strikes, notional)
        if rate is not None and not np.isclose((payoffs > 0).mean(), rate):
            raise ValueError("The chosen strike cannot reproduce that hit rate at this precision.")
        details = pd.DataFrame({"index": yearly, "strike": strikes, "payoff": payoffs})
        return PricingResult(float(strike), details, burn_price(payoffs, k=self.__vol_factor))
