"""Readers for the station files in ``WeatherDerivatives/`` (locations and their index weights)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import PROJECT_ROOT

#: Folder holding the input files shipped with the project guide.
INPUT_DIR = PROJECT_ROOT / "WeatherDerivatives"

#: Météo-France stations with their 2020 gas-consumption ratios (%), used for the temperature index.
GAS_STATIONS_FILE = INPUT_DIR / "weather_stations_coordinates_2020.xlsx"
WIND_STATIONS_FILE = INPUT_DIR / "french_wind_power_distribution.xlsx"

STATION_COLUMNS = ["name", "code", "ratio", "lon", "lat"]


def load_gas_stations(path: str | Path = GAS_STATIONS_FILE) -> pd.DataFrame:
    """Temperature stations and their weights, one row per station.

    Columns: ``name`` (str), ``code`` (str, Météo-France code), ``ratio`` (float, % of French gas
    consumption in 2020; they sum to 100), ``lon`` and ``lat`` (float, degrees).

    The sheet has a title block above the table and a ``Total`` row below it; both are dropped.
    The header row is found by its content, so a moved table still loads.
    """
    raw = pd.read_excel(path, header=None)
    header = _find_header_row(raw, "Weather Station Code")
    table = raw.iloc[header + 1:].copy()
    table.columns = [str(c).strip() for c in raw.iloc[header]]
    table = table.rename(columns={
        "Weather Station Name": "name",
        "Weather Station Code": "code",
        "2020 Ratio (%)": "ratio",
        "Longitude (°)": "lon",
        "Latitude (°)": "lat",
    })
    missing = set(STATION_COLUMNS) - set(table.columns)
    if missing:
        raise ValueError(f"{Path(path).name}: columns {sorted(missing)} not found, got {list(table.columns)}.")

    table = table[STATION_COLUMNS]
    table = table[pd.to_numeric(table["code"], errors="coerce").notna()]  # drops the Total row and blanks
    out = pd.DataFrame({
        "name": table["name"].astype(str).str.strip(),
        "code": pd.to_numeric(table["code"]).astype("int64").astype(str),
        "ratio": pd.to_numeric(table["ratio"]).astype("float64"),
        "lon": pd.to_numeric(table["lon"]).astype("float64"),
        "lat": pd.to_numeric(table["lat"]).astype("float64"),
    }).reset_index(drop=True)

    if out["name"].duplicated().any():
        raise ValueError(f"Duplicate station names: {sorted(out.loc[out['name'].duplicated(), 'name'])}.")
    if (out["ratio"] < 0).any():
        raise ValueError("Negative ratio in the station file.")
    return out


def _find_header_row(raw: pd.DataFrame, marker: str) -> int:
    for i, row in raw.iterrows():
        if any(str(v).strip() == marker for v in row.values):
            return int(i)
    raise ValueError(f"No header row containing {marker!r}.")

def load_wind_stations(path: str | Path = WIND_STATIONS_FILE, coordinates_path: str | Path = GAS_STATIONS_FILE) -> pd.DataFrame:
    """Wind stations and their weights, same columns as :func:`load_gas_stations`.

    ``ratio`` is the share (%) of national wind generation. The wind file has no coordinates, so
    ``lon`` and ``lat`` come from the gas station file, matched on the Météo-France code.
    """
    raw = pd.read_excel(path, header=None)
    header = _find_header_row(raw, "Station Code")
    table = raw.iloc[header + 1:].copy()
    table.columns = [str(c).strip() for c in raw.iloc[header]]
    table = table[pd.to_numeric(table["Station Code"], errors="coerce").notna()]  # drops the Total row

    wind = pd.DataFrame({
        "code": pd.to_numeric(table["Station Code"]).astype("int64").astype(str),
        "ratio": pd.to_numeric(table["National Generation Share (%)"]).astype("float64"),
    })
    coordinates = load_gas_stations(coordinates_path)[["name", "code", "lon", "lat"]]
    out = wind.merge(coordinates, on="code", how="left", validate="one_to_one")

    missing = out.loc[out["lon"].isna(), "code"].tolist()
    if missing:
        raise ValueError(f"No coordinates for wind stations {missing}.")
    return out[STATION_COLUMNS]