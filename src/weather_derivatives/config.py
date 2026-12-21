"""Project-wide constants: API URL, paths and time conventions."""

from __future__ import annotations

from pathlib import Path

#: Open-Meteo historical (reanalysis) archive endpoint.
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

#: Repository root (src/weather_derivatives/config.py -> parents[2]).
PROJECT_ROOT = Path(__file__).resolve().parents[2]

#: Default on-disk cache for API pulls (gitignored).
CACHE_DIR = PROJECT_ROOT / "data" / "cache"

#: Local time zone used for daily and gas-day aggregation.
LOCAL_TZ = "Europe/Paris"

#: A gas day runs from 06:00 to 06:00 local time and is labelled by its start date.
GAS_DAY_START_HOUR = 6

#: A local day has 23, 24 or 25 hours (DST). Days with fewer valid hours are dropped.
MIN_HOURS_PER_DAY = 23
