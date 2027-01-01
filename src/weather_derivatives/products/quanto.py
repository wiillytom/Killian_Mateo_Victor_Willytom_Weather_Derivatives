"""
Quanto weather derivatives: payoff on a temperature index and the PEG gas price.
"""

from __future__ import annotations

import pandas as pd

from .quanto_utils import season_year, select_season
from ..pricing import call_payoff, put_payoff

REFERENCE_MONTH = {"winter": 9, "summer": 3}  # Last month before the season starts

def reference_price(price: pd.Series, season: str) -> pd.Series:
    """
    Price level known just before each season: mean of September (winter) or March (summer).

    ARGS:
    price: pd.Series      ->    Daily gas price indexed by date
    season: str           ->    "winter" or "summer"

    RETURNS:
    return: pd.Series     ->    One reference price per season year (Sep 2016 -> winter 2017)
    """

    days = price[price.index.month == REFERENCE_MONTH[season]]
    reference = days.groupby(days.index.year).mean()

    if season == "winter":
        reference.index = reference.index + 1
        
    return reference.rename_axis("season_year")


def rebase_prices(price: pd.Series, season: str, years: range, target_level: float) -> pd.Series:
    """
    Bring past prices to today's level: price / reference of its season * target_level.

    ARGS:
    price: pd.Series        ->    Daily gas price indexed by date
    season: str             ->    "winter" or "summer"
    years: range            ->    Season years to keep
    target_level: float     ->    Reference price of the contract being priced 

    RETURNS:
    return: pd.Series       ->    Rebased daily prices of the selected seasons
    """

    selected = select_season(price, season, years)
    reference = reference_price(price, season).reindex(season_year(selected.index)).to_numpy()

    return selected / reference * target_level

def daily_normals(temperature: pd.Series, window: int = 31) -> pd.Series:
    """
    Normal temperature of each day of the year: historical mean, smoothed over ``window`` days
    The smoothing wraps around the year end, so late December and early January join up

    ARGS:
    temperature: pd.Series    ->    Daily temperature indexed by date 
    window: int               ->    Smoothing window in days (odd number)

    RETURNS:
    return: pd.Series         ->    Normal temperature indexed by day of year, 1 to 366 
    """

    by_day = temperature.groupby(temperature.index.dayofyear).mean()
    half = window // 2
    padded = pd.concat([by_day.iloc[-half:], by_day, by_day.iloc[:half]])

    return padded.rolling(window, center=True).mean().iloc[half:-half]


def temperature_strikes(index: pd.DatetimeIndex, normals: pd.Series, delta: float, season: str) -> pd.Series:
    """
    One temperature strike per day: normal - delta in winter, normal + delta in summer

    ARGS:
    index: pd.DatetimeIndex    ->    Days that need a strike
    normals: pd.Series         ->    Output of daily_normals
    delta: float               ->    Distance to the normal 
    season: str                ->    "winter" or "summer"

    RETURNS:
    return: pd.Series          ->    Temperature strike of each day
    """

    sign = -1 if season == "winter" else 1

    return pd.Series(normals.loc[index.dayofyear].to_numpy() + sign * delta, index=index)

def quanto_payoff(temperature: pd.Series, price: pd.Series, temp_strike: pd.Series, price_strike: float,
                  season: str, notional: float = 10_000) -> pd.Series:
    """
    Daily quanto payoff: notional * temperature leg * price leg
    Winter pays when it is cold and gas is expensive, summer when it is hot and gas is cheap

    ARGS:
    temperature: pd.Series    ->    Daily temperature
    price: pd.Series          ->    Rebased daily gas price, same dates 
    temp_strike: pd.Series    ->    Temperature strike of each day
    price_strike: float       ->    Price strike 
    season: str               ->    "winter" or "summer"
    notional: float           ->    € per °C and per €/MWh

    RETURNS:
    return: pd.Series         ->    Payoff of each day
    """

    if season == "winter":
        temp_leg = put_payoff(temperature, temp_strike, 1)
        price_leg = call_payoff(price, price_strike, 1)
    else:
        temp_leg = call_payoff(temperature, temp_strike, 1)
        price_leg = put_payoff(price, price_strike, 1)

    return notional * temp_leg * price_leg