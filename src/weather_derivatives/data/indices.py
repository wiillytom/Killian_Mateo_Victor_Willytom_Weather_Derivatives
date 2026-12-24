"""Country-level weather indices built from weighted stations."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from ..domain.location import Location
from .container import MarketDataContainer


def weighted_index(
    container: MarketDataContainer,
    weights: Mapping[str, float] | pd.Series,
    name: str = "France",
    variable: str | None = None,
    model: str | None = None,
) -> MarketDataContainer:
    """One weighted index across stations, returned as a single-location container.

    The index is ``sum_i w_i * x_i(t) / sum_i w_i`` at each timestamp (see
    :meth:`MarketDataContainer.weighted_average`; an hour where any station is missing is NaN).

    It comes back as a container, not a bare Series, so the usual tools still apply, e.g.
    ``weighted_index(temp, w).aggregate("gasday")``. Build the index on hourly data and aggregate
    afterwards, as the guide asks: for a mean the two orders give the same number when no hour is
    missing, but this order keeps the gas-day rules (local time, 23-hour minimum) in one place.

    The index location gets the weighted centroid of the stations as coordinates; it is a label,
    not a point to query.
    """
    w = pd.Series(weights, dtype="float64")
    series = container.weighted_average(w, variable=variable, model=model, name=name)

    # weighted_average has already checked the selection holds one (variable, model) pair.
    sub = container.select(location=list(w.index), variable=variable, model=model)
    var, mdl = sub.variables[0].value, sub.models[0].value

    frame = series.to_frame()
    frame.columns = pd.MultiIndex.from_tuples([(name, var, mdl)])
    locs = container.locations
    lon = float(np.average([locs[n].lon for n in w.index], weights=w.values))
    lat = float(np.average([locs[n].lat for n in w.index], weights=w.values))
    return MarketDataContainer(frame, {name: Location(name, lon, lat)}, container.frequency, container.period)
