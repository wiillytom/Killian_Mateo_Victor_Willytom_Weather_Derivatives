"""DataSource: queries the Open-Meteo historical archive and returns a MarketDataContainer."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd
import requests

from ..config import ARCHIVE_URL, CACHE_DIR
from ..domain.location import Location, as_locations
from .container import LEVELS, MarketDataContainer
from .endpoints import Aggregation, Endpoint, MeteoVariable, WeatherModel

log = logging.getLogger(__name__)

DateLike = date | str | pd.Timestamp


class OpenMeteoError(RuntimeError):
    """The API answered with an error (bad parameter, out-of-range date, rate limit after retries...)."""


class DataSource:
    """Client of the Open-Meteo historical archive.

    One call gives a container::

        src = DataSource()
        temp = src.query({"Paris": [2.35, 48.86], "Lyon": [4.84, 45.76]},
                         "2015-01-01", "2025-12-31",
                         Endpoint.TEMPERATURE_2M_BEST_MATCH, aggregate="gasday")

    What it handles:

    - **endpoints**: ``Endpoint`` members, ``"temperature_2m@era5"`` strings, or ``variables=`` x ``models=``.
    - **batching**: several locations per HTTP request, one request per model.
    - **time zones**: data are requested in UTC; one extra day is fetched on each side so the local
      ``d24`` / ``gasday`` aggregation of the first and last day is complete.
    - **units**: wind in m/s (the API default is km/h).
    - **retries**: on HTTP 429 / 5xx and network errors, with exponential back-off.
    - **cache**: each (location, model, variables, window) pull is stored as parquet, so re-running a
      notebook does not hit the API again. ``cache=False`` disables it, a path moves it.
    """

    def __init__(
        self,
        url: str = ARCHIVE_URL,
        *,
        cache: bool | str | Path = True,
        session: requests.Session | None = None,
        timeout: float = 120.0,
        max_retries: int = 4,
        backoff: float = 5.0,
        batch_size: int = 10,
        wind_speed_unit: str = "ms",
        api_key: str | None = None,
    ) -> None:
        self.url = url
        self.cache_dir: Path | None = CACHE_DIR if cache is True else (Path(cache) if cache else None)
        self.session = session or requests.Session()
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff
        self.batch_size = max(1, int(batch_size))
        self.wind_speed_unit = wind_speed_unit
        self.api_key = api_key

    def __repr__(self) -> str:
        return f"DataSource(url={self.url!r}, cache={str(self.cache_dir) if self.cache_dir else None})"

    # ---- public API ------------------------------------------------------------------------------------------
    def query(
        self,
        locations: Any,
        start: DateLike,
        end: DateLike,
        endpoints: Endpoint | str | Iterable[Endpoint | str] | None = None,
        *,
        variables: MeteoVariable | str | Iterable[MeteoVariable | str] | None = None,
        models: WeatherModel | str | Iterable[WeatherModel | str] | None = None,
        aggregate: Aggregation | str | None = None,
    ) -> MarketDataContainer:
        """Fetch ``endpoints`` for every location between ``start`` and ``end`` (inclusive dates).

        ``locations``: ``{"Paris": [lon, lat]}``, a ``Location``, a list of them, or a DataFrame with name/lon/lat.
        ``endpoints``: a list of ``Endpoint``; or leave it out and give ``variables`` (and ``models``,
        default ``best_match``). ``aggregate``: None (hourly), ``"d24"`` or ``"gasday"``.
        """
        locs = as_locations(locations)
        if not locs:
            raise ValueError("No locations given.")
        eps = self._resolve_endpoints(endpoints, variables, models)
        start_d, end_d = _to_date(start), _to_date(end)
        if end_d < start_d:
            raise ValueError(f"end {end_d} is before start {start_d}.")
        for e in eps:
            info = e.model.info
            if start_d < info.start or (info.end is not None and start_d > info.end):
                raise ValueError(f"{e}: model {e.model.value} covers {info.start} -> {info.end or 'today'}, "
                                 f"not {start_d}.")

        # One extra day each side for local-time aggregation; never ask for the future.
        fetch_start = start_d - timedelta(days=1)
        fetch_end = min(end_d + timedelta(days=1), date.today())
        if fetch_end < start_d:
            raise ValueError(f"start {start_d} is in the future.")

        by_model: dict[WeatherModel, list[MeteoVariable]] = defaultdict(list)
        for e in eps:
            by_model[e.model].append(e.variable)

        frames: list[pd.DataFrame] = []
        for model, variables_ in by_model.items():
            frames.append(self._fetch_model(list(locs.values()), model, variables_, fetch_start, fetch_end))

        data = pd.concat(frames, axis=1)
        container = MarketDataContainer(data, locs, Aggregation.HOURLY, (start_d, end_d))
        return container.aggregate(aggregate) if Aggregation.parse(aggregate) is not Aggregation.HOURLY else container

    def query_point(
        self,
        lon: float,
        lat: float,
        start: DateLike,
        end: DateLike,
        endpoints: Endpoint | str | Iterable[Endpoint | str] | None = None,
        *,
        name: str = "point",
        **kwargs: Any,
    ) -> MarketDataContainer:
        """Same as :meth:`query` for a single (lon, lat) point."""
        return self.query(Location(name, lon, lat), start, end, endpoints, **kwargs)

    def clear_cache(self) -> int:
        """Delete the cached pulls. Returns the number of files removed."""
        if not self.cache_dir or not self.cache_dir.exists():
            return 0
        files = list(self.cache_dir.glob("om_*.parquet"))
        for f in files:
            f.unlink()
        return len(files)

    # ---- internals -------------------------------------------------------------------------------------------
    @staticmethod
    def _resolve_endpoints(endpoints, variables, models) -> list[Endpoint]:
        if endpoints is not None and (variables is not None or models is not None):
            raise ValueError("Give either endpoints or variables/models, not both.")
        if endpoints is not None:
            if isinstance(endpoints, (Endpoint, str, tuple)):
                endpoints = [endpoints]
            eps = [Endpoint.parse(e) for e in endpoints]
        else:
            if variables is None:
                raise ValueError("Give endpoints, or variables (and optionally models).")
            if isinstance(variables, (MeteoVariable, str)):
                variables = [variables]
            if models is None:
                models = [WeatherModel.BEST_MATCH]
            elif isinstance(models, (WeatherModel, str)):
                models = [models]
            eps = Endpoint.combine(variables, models)
        return list(dict.fromkeys(eps))

    def _fetch_model(self, locations: list[Location], model: WeatherModel, variables: list[MeteoVariable],
                     start: date, end: date) -> pd.DataFrame:
        variables = list(dict.fromkeys(variables))
        frames: dict[str, pd.DataFrame] = {}
        todo: list[Location] = []
        for loc in locations:
            cached = self._cache_read(loc, model, variables, start, end)
            if cached is None:
                todo.append(loc)
            else:
                frames[loc.name] = cached

        for i in range(0, len(todo), self.batch_size):
            batch = todo[i:i + self.batch_size]
            log.info("Open-Meteo: %s %s for %d location(s), %s -> %s", model.value,
                     ",".join(v.value for v in variables), len(batch), start, end)
            payload = self._request(batch, model, variables, start, end)
            for loc, block in zip(batch, payload):
                df = _parse_hourly(block, model, variables)
                frames[loc.name] = df
                self._cache_write(df, loc, model, variables, start, end)

        cols = []
        for loc in locations:
            df = frames[loc.name]
            df.columns = pd.MultiIndex.from_tuples([(loc.name, v, model.value) for v in df.columns],
                                                   names=list(LEVELS))
            cols.append(df)
        return pd.concat(cols, axis=1)

    def _request(self, batch: Sequence[Location], model: WeatherModel, variables: list[MeteoVariable],
                 start: date, end: date) -> list[dict]:
        params = {
            "latitude": ",".join(f"{l.lat:.6f}" for l in batch),
            "longitude": ",".join(f"{l.lon:.6f}" for l in batch),
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "hourly": ",".join(v.value for v in variables),
            "models": model.value,
            "timezone": "GMT",
            "timeformat": "unixtime",
            "wind_speed_unit": self.wind_speed_unit,
        }
        if self.api_key:
            params["apikey"] = self.api_key

        for attempt in range(self.max_retries + 1):
            try:
                resp = self.session.get(self.url, params=params, timeout=self.timeout)
            except (requests.ConnectionError, requests.Timeout) as exc:
                if attempt == self.max_retries:
                    raise OpenMeteoError(f"Network error after {attempt + 1} attempts: {exc}") from exc
                self._sleep(attempt, None)
                continue
            if resp.status_code == 429 and _long_wait(resp):
                # Hourly / daily quota: retrying within this call is pointless, say when to come back.
                raise OpenMeteoError(f"HTTP 429: {_reason(resp)} (Retry-After: {resp.headers.get('Retry-After')}s). "
                                     "Pulls already in the cache still work.")
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt == self.max_retries:
                    raise OpenMeteoError(f"HTTP {resp.status_code} after {attempt + 1} attempts: {_reason(resp)}")
                self._sleep(attempt, resp.headers.get("Retry-After"))
                continue
            if resp.status_code != 200:
                raise OpenMeteoError(f"HTTP {resp.status_code}: {_reason(resp)}")
            payload = resp.json()
            payload = payload if isinstance(payload, list) else [payload]
            if len(payload) != len(batch):
                raise OpenMeteoError(f"Asked for {len(batch)} locations, got {len(payload)}.")
            return payload
        raise AssertionError("unreachable")

    def _sleep(self, attempt: int, retry_after: str | None) -> None:
        try:
            wait = float(retry_after) if retry_after else self.backoff * 2 ** attempt
        except ValueError:
            wait = self.backoff * 2 ** attempt
        wait = min(wait, 120.0)
        log.warning("Open-Meteo busy, retrying in %.0fs", wait)
        time.sleep(wait)

    # ---- cache -----------------------------------------------------------------------------------------------
    def _cache_path(self, loc: Location, model: WeatherModel, variables: list[MeteoVariable],
                    start: date, end: date) -> Path | None:
        if self.cache_dir is None:
            return None
        key = json.dumps([self.url, round(loc.lon, 4), round(loc.lat, 4), model.value,
                          sorted(v.value for v in variables), str(start), str(end), self.wind_speed_unit])
        digest = hashlib.sha1(key.encode()).hexdigest()[:16]
        return self.cache_dir / f"om_{model.value}_{digest}.parquet"

    def _cache_read(self, loc, model, variables, start, end) -> pd.DataFrame | None:
        path = self._cache_path(loc, model, variables, start, end)
        if path is None or not path.exists():
            return None
        try:
            return pd.read_parquet(path)
        except Exception:  # corrupt file: refetch
            log.warning("Ignoring unreadable cache file %s", path)
            return None

    def _cache_write(self, df: pd.DataFrame, loc, model, variables, start, end) -> None:
        path = self._cache_path(loc, model, variables, start, end)
        if path is None:
            return
        # Do not cache pulls whose last day is still missing (recent data not yet published).
        if df.empty or df.iloc[-24:].isna().all().any():
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)


def _parse_hourly(block: dict, model: WeatherModel, variables: list[MeteoVariable]) -> pd.DataFrame:
    if block.get("error"):
        raise OpenMeteoError(block.get("reason", "unknown error"))
    hourly = block.get("hourly") or {}
    if "time" not in hourly:
        raise OpenMeteoError(f"No hourly data in the response: {list(block)}")
    index = pd.to_datetime(hourly["time"], unit="s", utc=True)
    out = {}
    for v in variables:
        # Single-model responses use the plain name, multi-model ones add a suffix.
        values = hourly.get(v.value, hourly.get(f"{v.value}_{model.value}"))
        if values is None:
            raise OpenMeteoError(f"{v.value} is missing from the {model.value} response.")
        out[v.value] = pd.to_numeric(pd.Series(values, index=index), errors="coerce").astype("float64")
    df = pd.DataFrame(out, index=index)
    df.index.name = "time"
    return df


def _long_wait(resp: requests.Response) -> bool:
    try:
        if float(resp.headers.get("Retry-After") or 0) > 300:
            return True
    except ValueError:
        pass
    reason = _reason(resp).lower()
    return "daily" in reason or "hourly" in reason


def _reason(resp: requests.Response) -> str:
    try:
        return resp.json().get("reason", resp.text[:300])
    except ValueError:
        return resp.text[:300]


def _to_date(value: DateLike) -> date:
    return pd.Timestamp(value).date()
