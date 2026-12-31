"""
Quanto weather derivatives: payoff on a temperature index and the PEG gas price.
"""

from __future__ import annotations

import pandas as pd

from .quanto_utils import season_year, select_season

REFERENCE_MONTH = {"winter": 9, "summer": 3}  # Last month before the season starts

def reference_price(price: pd.Series, season: str) -> pd.Series:
    """
    Price level known just before each season: mean of September (winter) or March (summer).

    ARGS:
    price: pd.Series      ->    Daily gas price indexed by date (€/MWh)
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