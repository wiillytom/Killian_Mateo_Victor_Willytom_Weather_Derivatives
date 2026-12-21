"""The two functions the project guide asks for, as thin wrappers over :class:`DataSource`.

They keep the guide's signatures and return DataFrames. For anything else, use ``DataSource().query(...)``,
which returns a :class:`MarketDataContainer`.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import pandas as pd

from .endpoints import Aggregation
from .source import DataSource


def get_histo_weather_point(
    lon: float = 2.3522219,
    lat: float = 48.856614,
    sd: str = "2018-01-01",
    ed: str = "2023-08-01",
    meteovar: Sequence[str] = ("windspeed_10m", "windspeed_100m"),
    aggregate: str | None = None,
    models: Sequence[str] = ("best_match",),
    source: DataSource | None = None,
) -> pd.DataFrame:
    """Historical weather at one point. Columns: one per variable (``variable@model`` if several models).

    ``aggregate``: None (hourly, UTC index), ``"d24"`` (Europe/Paris day) or ``"gasday"`` (06:00 -> 06:00).
    """
    container = (source or DataSource()).query_point(
        lon, lat, sd, ed, variables=_as_list(meteovar), models=_as_list(models), aggregate=Aggregation.parse(aggregate)
    )
    df = container.to_frame(droplevels=False).droplevel("location", axis=1)
    return _flatten(df)


def get_histo_weather_multi_points(
    pts: Mapping[str, Sequence[float]],
    sd: str = "2018-01-01",
    ed: str = "2023-08-01",
    meteovar: Sequence[str] = ("windspeed_10m", "windspeed_100m"),
    aggregate: str | None = None,
    models: Sequence[str] = ("best_match",),
    source: DataSource | None = None,
) -> pd.DataFrame:
    """Historical weather at several points, ``pts = {"Paris": [lon, lat], ...}``.

    Columns are a MultiIndex ``(location, variable)``, or ``(location, variable, model)`` with several models.
    """
    container = (source or DataSource()).query(
        pts, sd, ed, variables=_as_list(meteovar), models=_as_list(models), aggregate=Aggregation.parse(aggregate)
    )
    df = container.to_frame(droplevels=False)
    if df.columns.get_level_values("model").nunique() == 1:
        df = df.droplevel("model", axis=1)
    return df


def _as_list(value) -> list:
    return [value] if isinstance(value, str) else list(value)


def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    if df.columns.get_level_values("model").nunique() == 1:
        df.columns = df.columns.get_level_values("variable")
    else:
        df.columns = [f"{v}@{m}" for v, m in df.columns]
    return df
