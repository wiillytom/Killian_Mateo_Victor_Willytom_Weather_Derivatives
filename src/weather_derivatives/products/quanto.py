"""
Quanto weather derivatives: payoff on a temperature index and the PEG gas price.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import LOCAL_TZ
from ..data.stations import INPUT_DIR

PEG_SPOT_FILE = INPUT_DIR / "peg_spot.csv"

def load_peg_spot(path: str | Path = PEG_SPOT_FILE) -> pd.DataFrame:
    """
    Daily PEG spot prices. Columns: ``datetime`` (naive local date) and ``price`` (€/MWh).

    The file stamps each day at 22:00 or 23:00 UTC, which is midnight in Paris. Converting to
    local time gives the right date; reading the stamp as is would shift every price by one day.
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