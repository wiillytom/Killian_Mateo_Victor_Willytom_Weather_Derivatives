"""Temperature trend: detection, and the two ways of taking it into account when pricing.

Why it matters
--------------
Burn analysis prices a contract on the payoffs it *would have* paid in past years. If the climate
is warming, an old winter is colder than a winter of the contract year would be, so the raw
history overstates cold-weather payoffs (HDD calls) and understates warm-weather ones.

Detection
---------
:func:`fit_seasonal_trend` regresses the daily series on a linear time trend plus annual harmonics
(the seasonal cycle). Daily temperature anomalies are strongly autocorrelated, so plain OLS standard
errors are far too small; we use Newey-West (HAC) errors. :func:`fit_linear_trend` is the simple
version on one value per year (OLS, no autocorrelation issue but few points).

The two treatments
------------------
Both bring every historical year to the climate of a ``target`` year (normally the contract year)
using the fitted slope ``b``. Year ``y`` is moved by ``b * (target - y)``.

(i) Act on the strike, :func:`trend_adjusted_strikes`. The data are left as they are. The trend is
    fitted on the yearly index ``I_y`` (e.g. Q1 cold days) and each past year gets its own strike
    ``K_y = K - b_I * (target - y)``. Since ``max(I_y + b_I (target - y) - K, 0) = max(I_y - K_y, 0)``,
    this is the same as shifting the yearly index, done on the contract side.

(ii) Act on the underlying, :func:`detrend`. The daily temperature is shifted,
    ``T*_t = T_t + b_T * (target - year(t))``, and the index is recomputed from ``T*``. The weather
    of each day (anomalies, cold spells) is kept; only the climate level moves.

They agree when the index is linear in temperature (e.g. a mean temperature). They differ for
threshold indices such as "days below 5 °C": (i) assumes the index itself moves linearly with time,
(ii) lets the threshold act on the shifted temperatures, which captures that a warming of 0.5 °C
removes many cold days in a cold year and almost none in a mild one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

#: Default Newey-West lag for daily data: residual autocorrelation is gone by about 30 days.
DEFAULT_HAC_LAGS = 60


@dataclass(frozen=True)
class TrendFit:
    """A fitted linear trend. Time is measured in years.

    ``slope`` is per year (°C/year for temperature, index units/year for a yearly index).
    ``level`` is the trend value at ``origin`` (a decimal year), seasonality removed.
    """

    slope: float
    level: float
    origin: float
    stderr: float
    pvalue: float
    n: int
    method: str

    @property
    def per_decade(self) -> float:
        return 10.0 * self.slope

    def is_significant(self, alpha: float = 0.05) -> bool:
        return self.pvalue < alpha

    def conf_int(self, alpha: float = 0.05) -> tuple[float, float]:
        """Confidence interval on the slope (normal approximation)."""
        z = stats.norm.ppf(1 - alpha / 2)
        return self.slope - z * self.stderr, self.slope + z * self.stderr

    def value_at(self, years: float | np.ndarray) -> float | np.ndarray:
        """Trend level at decimal years (seasonality excluded)."""
        return self.level + self.slope * (np.asarray(years, dtype="float64") - self.origin)

    def summary(self) -> pd.Series:
        """One row for a comparison table. The confidence interval is per decade, like ``slope / decade``."""
        lo, hi = self.conf_int()
        return pd.Series({
            "method": self.method, "n": self.n, "slope / year": self.slope, "slope / decade": self.per_decade,
            "95% CI low": 10.0 * lo, "95% CI high": 10.0 * hi, "std error": self.stderr, "p-value": self.pvalue,
        })


# ---- fitting ------------------------------------------------------------------------------------------------
def decimal_year(index: pd.DatetimeIndex) -> np.ndarray:
    """2021-07-02 -> about 2021.5. Each day is placed at its middle."""
    index = pd.DatetimeIndex(index)
    days = np.where(index.is_leap_year, 366.0, 365.0)
    return index.year.to_numpy() + (index.day_of_year.to_numpy() - 0.5) / days


def fit_seasonal_trend(series: pd.Series, harmonics: int = 3, hac_lags: int = DEFAULT_HAC_LAGS) -> TrendFit:
    """Trend of a daily series with a seasonal cycle, tested with Newey-West standard errors.

    Model: ``x_t = a + b * (t - t0) + sum_k [c_k cos(2 pi k t) + d_k sin(2 pi k t)] + e_t``, with ``t`` in
    decimal years and ``t0`` the middle of the sample. ``hac_lags = 0`` gives plain OLS errors.
    """
    s = series.dropna()
    if len(s) < 2 * 365:
        raise ValueError("Need at least two years of daily data to separate trend from season.")
    t = decimal_year(s.index)
    origin = float(np.round((t.min() + t.max()) / 2, 6))
    cols = [np.ones_like(t), t - origin]
    for k in range(1, harmonics + 1):
        cols += [np.cos(2 * np.pi * k * t), np.sin(2 * np.pi * k * t)]
    X = np.column_stack(cols)
    y = s.to_numpy(dtype="float64")
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    cov = _newey_west(X, y - X @ beta, hac_lags)
    se = float(np.sqrt(cov[1, 1]))
    z = beta[1] / se
    return TrendFit(float(beta[1]), float(beta[0]), origin, se, float(2 * stats.norm.sf(abs(z))), len(s),
                    f"daily OLS + {harmonics} harmonics, Newey-West {hac_lags} lags")


def fit_linear_trend(values_by_year: pd.Series) -> TrendFit:
    """OLS trend of one value per year (index: the years as integers). Uses a t-test on the slope."""
    s = values_by_year.dropna()
    if len(s) < 3:
        raise ValueError("Need at least 3 years.")
    years = np.asarray(s.index, dtype="float64")
    r = stats.linregress(years, s.to_numpy(dtype="float64"))
    origin = float(years.mean())
    return TrendFit(float(r.slope), float(r.intercept + r.slope * origin), origin, float(r.stderr),
                    float(r.pvalue), len(s), "yearly OLS, t-test")


def _newey_west(X: np.ndarray, e: np.ndarray, lags: int) -> np.ndarray:
    """HAC covariance of OLS coefficients with Bartlett weights."""
    bread = np.linalg.inv(X.T @ X)
    Xe = X * e[:, None]
    meat = Xe.T @ Xe
    for lag in range(1, min(lags, len(e) - 1) + 1):
        g = Xe[lag:].T @ Xe[:-lag]
        meat += (1.0 - lag / (lags + 1.0)) * (g + g.T)
    return bread @ meat @ bread


# ---- (i) act on the strike ------------------------------------------------------------------------
def trend_adjusted_strikes(strike: float, index_by_year: pd.Series, target_year: int,
                           fit: TrendFit | None = None, slope: float | None = None) -> pd.Series:
    """One strike per historical year, so that year's payoff is what it would be in ``target_year``'s climate.

    ``K_y = K - b * (target_year - y)``. The index slope ``b`` (index units per year) is, in order:
    ``slope`` if given (e.g. from :func:`implied_index_slope`), else ``fit.slope``, else the OLS trend of
    ``index_by_year`` itself (:func:`fit_linear_trend`). For a cold-day index under warming ``b < 0``,
    so old years get a higher strike and pay less, as they would in today's climate.
    """
    if fit is not None and slope is not None:
        raise ValueError("Give fit or slope, not both.")
    if slope is None:
        slope = (fit or fit_linear_trend(index_by_year)).slope
    years = np.asarray(index_by_year.index, dtype="int64")
    return pd.Series(strike - slope * (target_year - years), index=index_by_year.index, name="strike")


def implied_index_slope(temperature: pd.Series, temperature_fit: TrendFit,
                        index_fn: Callable[[pd.Series], pd.Series], delta: float = 0.5) -> float:
    """Index trend (units per year) implied by the *temperature* trend, for :func:`trend_adjusted_strikes`.

    The slope of a yearly index fitted on its own few values is very noisy. Instead, measure how much
    the index moves when the whole temperature series is shifted by ``± delta`` °C,

        dI/dT = mean over years of [I(T + delta) - I(T - delta)] / (2 delta),

    and convert the temperature trend: ``b_I = dI/dT * b_T``. With this slope the strike method uses the
    same warming estimate as :func:`detrend`; what is left between the two is that the strike method
    moves every year by the same average amount, while detrending lets each year react on its own
    (more in winters with many days near a threshold).

    ``index_fn`` maps a daily temperature series to one value per year, e.g.
    ``lambda T: period_index(hdd(T))``.
    """
    if delta <= 0:
        raise ValueError("delta must be positive.")
    up, down = index_fn(temperature + delta), index_fn(temperature - delta)
    sensitivity = float(((up - down) / (2.0 * delta)).mean())
    return sensitivity * temperature_fit.slope


# ---- (ii) act on the underlying ----------------------------------------------------------------
def detrend(series: pd.Series, fit: TrendFit, target_year: int) -> pd.Series:
    """Move every day to ``target_year``'s climate: ``x*_t = x_t + b * (target_year - year(t))``.

    The shift is by whole years, so a day keeps its place in the seasonal cycle (15 Jan 2016 becomes
    "15 January in the 2025 climate"). Day-to-day weather is unchanged; only the level moves.
    The trend inside a year (``b`` over 12 months, about 0.06 °C here) is left in on purpose: a
    contract covers part of one year, and all its days get the same climate shift.
    """
    years = pd.DatetimeIndex(series.index).year.to_numpy()
    out = series + fit.slope * (target_year - years)
    out.name = f"{series.name} (detrended to {target_year})" if series.name else f"detrended to {target_year}"
    return out
