"""
Helpers for the quantos: PEG price loader and winter/summer season selection.
"""

from __future__ import annotations
from pathlib import Path

import pandas as pd

from ..config import LOCAL_TZ
from ..data.stations import INPUT_DIR

PEG_SPOT_FILE = INPUT_DIR / "peg_spot.csv"

SEASON_MONTHS = {
    "winter": (10, 11, 12, 1, 2, 3),  # Q4-Q1
    "summer": (4, 5, 6, 7, 8, 9),     # Q2-Q3
}

def season_year(index: pd.DatetimeIndex) -> pd.Index:
    """
    Season label of each day: October to December count in the next year (Oct 2016 -> winter 2017)
    Summer months keep their calendar year

    ARGS:
    index: pd.DatetimeIndex    ->    Dates to label

    RETURNS:
    return: pd.Index           ->    Season year of each date, in the same order
    """

    return index.year + (index.month >= 10)


def select_season(daily: pd.Series, season: str, years: range) -> pd.Series:
    """
    Keep only the days that belong to the given season and season years

    ARGS:
    daily: pd.Series      ->    Daily series indexed by date (temperature, price or payoff)
    season: str           ->    "winter" (Oct-Mar) or "summer" (Apr-Sep)
    years: range          ->    Season years to keep

    RETURNS:
    return: pd.Series     ->    Selected days of ``daily``
    """

    in_season = daily.index.month.isin(SEASON_MONTHS[season])
    in_years = season_year(daily.index).isin(years)
    return daily[in_season & in_years]

def load_peg_spot(path: str | Path = PEG_SPOT_FILE) -> pd.DataFrame:
    """
    Load the daily PEG spot prices
    The file stamps each day at 22:00 or 23:00 UTC, ie. midnight in Paris 
    Dates are converted to local time, else every price would be one day early

    ARGS:
    path: str | Path         ->    CSV file to read

    RETURNS:
    return: pd.DataFrame     ->    Columns "datetime" & "price" 
    """

    raw = pd.read_csv(path, sep=";")
    raw.columns = ["datetime", "price"]
    utc = pd.to_datetime(raw["datetime"], utc=True)

    # UTC -> Paris time, then drop the time zone and keep only the date (e.g. 2014-12-31 23:00 UTC -> 2015-01-01)
    raw["datetime"] = utc.dt.tz_convert(LOCAL_TZ).dt.tz_localize(None).dt.normalize()

    out = raw.sort_values("datetime").reset_index(drop=True)

    # Data validation
    expected = pd.date_range(out["datetime"].iloc[0], out["datetime"].iloc[-1], freq="D")

    if len(out) != len(expected) or (out["datetime"] != expected).any():
        raise ValueError(f"{Path(path).name}: missing or duplicate days.")
    if out["price"].isna().any():
        raise ValueError(f"{Path(path).name}: missing prices.")
    
    return out