"""Weather indices, option payoffs and burn-analysis pricing (no data access here).

Burn analysis prices a contract on the payoffs it would have paid in past years:

    price = X̄ + k * σ_X,   X̄ = (1/n) Σ payoff_i,   σ_X = sqrt( Σ (payoff_i - X̄)² / (n - 1) )

with ``n`` the number of past periods (years) and ``k`` a risk loading (0.2 in the project guide).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

#: HDD threshold of the project guide: a day counts when its mean temperature is below 5 °C.
HDD_THRESHOLD = 5.0
WS_THRESHOLD = 8.0
Q1_MONTHS = (1, 2, 3)


# ---- indices -----------------------------------------------------------------------------------------------
def hdd(temperature: pd.Series, threshold: float = HDD_THRESHOLD) -> pd.Series:
    """HDD vector of the guide: 1 on a day whose mean temperature is below ``threshold``, else 0.

    It counts cold days rather than degrees, so a Q1 sum is a number of days. Missing days stay NaN.
    """
    out = (temperature < threshold).astype("float64").where(temperature.notna())
    out.name = f"HDD (T < {threshold:g} °C)"
    return out

def wind_vector(wind_speed: pd.Series, threshold: float = WS_THRESHOLD) -> pd.Series:
   """
   Wind vector of the guide: 1 on a day whose mean wind speed is above ``threshold``, else 0.

   Inequality more logical in this direction as 'natural' risk for wind 
   """
   out = (wind_speed > threshold).astype("float64").where(wind_speed.notna())
   out.name = f"Wind (WS > {threshold:g} m/s)"
   return out

def period_index(daily: pd.Series, months: Iterable[int] = Q1_MONTHS, how: str = "sum") -> pd.Series:
    """One value per year: ``daily`` reduced (``sum`` or ``mean``) over the given calendar months.

    ``period_index(hdd(T))`` is ``I_year``, the number of HDD days in Q1 of each year.
    """
    months = tuple(months)
    s = daily[daily.index.month.isin(months)]
    out = s.groupby(s.index.year).agg(how)
    out.index.name = "year"
    return out


# ---- payoffs -----------------------------------------------------------------------------------------------
def call_payoff(index: pd.Series | float, strike: pd.Series | float, notional: float) -> pd.Series | float:
    """``max(0, I - K) * notional``. ``strike`` may be one number or one strike per year."""
    return np.maximum(index - strike, 0.0) * notional


def put_payoff(index: pd.Series | float, strike: pd.Series | float, notional: float) -> pd.Series | float:
    """``max(0, K - I) * notional``."""
    return np.maximum(strike - index, 0.0) * notional


# ---- burn analysis -----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class BurnPrice:
    """Burn-analysis value of a set of historical payoffs."""

    mean: float
    std: float
    k: float
    n: int

    @property
    def price(self) -> float:
        return self.mean + self.k * self.std


def burn_price(payoffs: pd.Series | np.ndarray, k: float = 0.2) -> BurnPrice:
    """``X̄ + k σ_X`` with the sample standard deviation (n - 1)."""
    x = np.asarray(pd.Series(payoffs).dropna(), dtype="float64")
    if len(x) < 2:
        raise ValueError("Need at least two historical payoffs.")
    return BurnPrice(float(x.mean()), float(x.std(ddof=1)), float(k), len(x))
