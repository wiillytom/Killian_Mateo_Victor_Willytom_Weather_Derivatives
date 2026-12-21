"""MarketDataContainer: an immutable store of weather series, keyed by location, variable and model."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from ..config import GAS_DAY_START_HOUR, LOCAL_TZ, MIN_HOURS_PER_DAY
from ..domain.location import Location, as_locations
from .endpoints import Aggregation, Endpoint, MeteoVariable, WeatherModel

LEVELS = ("location", "variable", "model")

Selector = str | Iterable[str] | None


class MarketDataContainer:
    """Weather data in one wide DataFrame.

    - **index**: UTC hourly timestamps (``frequency == HOURLY``) or naive dates (``D24`` / ``GASDAY``,
      a gas day being labelled by the date it starts on).
    - **columns**: a 3-level MultiIndex ``(location, variable, model)`` of plain strings.

    The container never mutates: ``select``, ``between`` and ``aggregate`` return new containers.

    >>> c = DataSource().query({"Paris": [2.35, 48.86]}, "2024-01-01", "2024-12-31", ["temperature_2m"])
    >>> c.aggregate("gasday").series("Paris", "temperature_2m")
    """

    def __init__(
        self,
        data: pd.DataFrame,
        locations: Mapping[str, Location] | Iterable[Location] | None = None,
        frequency: Aggregation | str = Aggregation.HOURLY,
        period: tuple[date | str, date | str] | None = None,
    ) -> None:
        if not isinstance(data.columns, pd.MultiIndex) or data.columns.nlevels != 3:
            raise ValueError(f"data must have a 3-level column MultiIndex {LEVELS}.")
        data = data.copy()
        data.columns = data.columns.set_names(list(LEVELS))
        data.columns = pd.MultiIndex.from_tuples(
            [(str(l), str(v), str(m)) for l, v, m in data.columns], names=list(LEVELS)
        )
        if data.columns.has_duplicates:
            raise ValueError("Duplicate (location, variable, model) columns.")
        self._frequency = Aggregation.parse(frequency)
        if self._frequency is Aggregation.HOURLY:
            if not isinstance(data.index, pd.DatetimeIndex):
                raise ValueError("Hourly data needs a DatetimeIndex.")
            data.index = data.index.tz_localize("UTC") if data.index.tz is None else data.index.tz_convert("UTC")
            data.index = data.index.as_unit("ns")
            data.index.name = "time"
        else:
            data.index = pd.DatetimeIndex(data.index).as_unit("ns")
            data.index.name = "gas_day" if self._frequency is Aggregation.GASDAY else "date"
        self._data = data.sort_index().astype("float64")

        locs = as_locations(locations) if locations is not None else {}
        missing = set(self.location_names) - set(locs)
        if missing:
            raise ValueError(f"Coordinates missing for locations {sorted(missing)}.")
        self._locations = {n: locs[n] for n in self.location_names}
        self._period = None if period is None else (pd.Timestamp(period[0]).date(), pd.Timestamp(period[1]).date())

    # ---- descriptors -----------------------------------------------------------------------------------------
    @property
    def data(self) -> pd.DataFrame:
        """The full wide DataFrame (a copy)."""
        return self._data.copy()

    @property
    def frequency(self) -> Aggregation:
        return self._frequency

    @property
    def period(self) -> tuple[date, date] | None:
        """The requested (start, end) dates, inclusive. Hourly data may extend a day either side."""
        return self._period

    @property
    def locations(self) -> dict[str, Location]:
        return dict(self._locations)

    @property
    def location_names(self) -> list[str]:
        return list(dict.fromkeys(self._data.columns.get_level_values("location")))

    @property
    def variables(self) -> list[MeteoVariable]:
        return [MeteoVariable.parse(v) for v in dict.fromkeys(self._data.columns.get_level_values("variable"))]

    @property
    def models(self) -> list[WeatherModel]:
        return [WeatherModel.parse(m) for m in dict.fromkeys(self._data.columns.get_level_values("model"))]

    @property
    def endpoints(self) -> list[Endpoint]:
        pairs = dict.fromkeys(zip(self._data.columns.get_level_values("variable"),
                                  self._data.columns.get_level_values("model")))
        return [Endpoint.get(v, m) for v, m in pairs]

    @property
    def index(self) -> pd.DatetimeIndex:
        return self._data.index

    @property
    def empty(self) -> bool:
        return self._data.empty

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        if self._data.empty:
            return f"MarketDataContainer(empty, frequency={self._frequency.value})"
        idx = self._data.index
        fmt = "%Y-%m-%d %H:%M" if self._frequency is Aggregation.HOURLY else "%Y-%m-%d"
        locs = self.location_names
        shown = ", ".join(locs[:5]) + (f", ... (+{len(locs) - 5})" if len(locs) > 5 else "")
        return (
            f"MarketDataContainer(frequency={self._frequency.value}, rows={len(idx)}, "
            f"{idx[0].strftime(fmt)} -> {idx[-1].strftime(fmt)}{' UTC' if self._frequency is Aggregation.HOURLY else ''})\n"
            f"  locations ({len(locs)}): {shown}\n"
            f"  endpoints: {', '.join(str(e) for e in self.endpoints)}\n"
            f"  missing values: {int(self._data.isna().sum().sum())}"
        )

    # ---- selection -------------------------------------------------------------------------------------------
    def _mask(self, location: Selector, variable: Selector, model: Selector) -> np.ndarray:
        cols = self._data.columns
        mask = np.ones(len(cols), dtype=bool)
        for level, wanted, parse in (
            ("location", location, str),
            ("variable", variable, lambda v: MeteoVariable.parse(v).value),
            ("model", model, lambda m: WeatherModel.parse(m).value),
        ):
            if wanted is None:
                continue
            values = [wanted] if isinstance(wanted, str) else list(wanted)
            values = [parse(v) for v in values]
            unknown = set(values) - set(cols.get_level_values(level))
            if unknown:
                raise KeyError(f"No {level} {sorted(unknown)} in the container.")
            mask &= cols.get_level_values(level).isin(values)
        return mask

    def select(self, location: Selector = None, variable: Selector = None, model: Selector = None) -> "MarketDataContainer":
        """Sub-container. Each argument is a name, a list of names or None (keep all)."""
        sub = self._data.loc[:, self._mask(location, variable, model)]
        return self._new(sub)

    def __getitem__(self, location: str | list[str]) -> "MarketDataContainer":
        return self.select(location=location)

    def to_frame(self, location: Selector = None, variable: Selector = None, model: Selector = None,
                 droplevels: bool = True) -> pd.DataFrame:
        """Wide DataFrame of the selection. Column levels holding a single value are dropped by default."""
        df = self._data.loc[:, self._mask(location, variable, model)].copy()
        if droplevels and df.shape[1] > 0:
            constant = [lvl for lvl in LEVELS if df.columns.get_level_values(lvl).nunique() == 1]
            if len(constant) == len(LEVELS):
                constant = constant[1:]  # keep the location as the single column name
            df.columns = df.columns.droplevel(constant) if constant else df.columns
        return df

    def series(self, location: str | None = None, variable: str | None = None, model: str | None = None) -> pd.Series:
        """Exactly one series. Arguments can be omitted when the container holds a single value for them."""
        df = self._data.loc[:, self._mask(location, variable, model)]
        if df.shape[1] != 1:
            options = [str(c) for c in df.columns[:10]]
            raise KeyError(f"Selection matches {df.shape[1]} series, specify more: {options}")
        loc, var, mdl = df.columns[0]
        s = df.iloc[:, 0].copy()
        s.name = f"{loc}|{var}@{mdl}"
        return s

    def between(self, start: date | str | None = None, end: date | str | None = None) -> "MarketDataContainer":
        """Rows from ``start`` to ``end`` included (dates; for hourly data, whole UTC days)."""
        idx = self._data.index
        mask = np.ones(len(idx), dtype=bool)
        if start is not None:
            ts = pd.Timestamp(start)
            ts = ts.tz_localize(idx.tz) if idx.tz is not None and ts.tz is None else ts
            mask &= idx >= ts
        if end is not None:
            ts = pd.Timestamp(end)
            ts = ts.tz_localize(idx.tz) if idx.tz is not None and ts.tz is None else ts
            mask &= idx < ts + pd.Timedelta(days=1) if ts == ts.normalize() else idx <= ts
        return self._new(self._data.loc[mask])

    # ---- transformations -------------------------------------------------------------------------------------
    def aggregate(self, how: Aggregation | str | None, min_hours: int = MIN_HOURS_PER_DAY) -> "MarketDataContainer":
        """Hourly -> daily. ``d24``: calendar day in Europe/Paris. ``gasday``: 06:00 -> 06:00 Europe/Paris.

        Each variable uses its own reduction (mean for temperature and wind, sum for precipitation).
        A day with fewer than ``min_hours`` valid hours is NaN (23 by default, so DST days are kept), and the
        result is cut to the requested period when the container knows it.
        """
        how = Aggregation.parse(how)
        if how is self._frequency:
            return self
        if self._frequency is not Aggregation.HOURLY:
            raise ValueError(f"Cannot aggregate {self._frequency.value} data to {how.value}; start from hourly.")
        if how is Aggregation.HOURLY:
            raise ValueError("Cannot disaggregate daily data back to hourly.")

        # Group on local wall-clock time so a gas day is always 06:00 -> 06:00, also across DST changes.
        wall = self._data.index.tz_convert(LOCAL_TZ).tz_localize(None)
        shift = pd.Timedelta(hours=GAS_DAY_START_HOUR if how is Aggregation.GASDAY else 0)
        day = (wall - shift).normalize()

        pieces = []
        for var in dict.fromkeys(self._data.columns.get_level_values("variable")):
            block = self._data.loc[:, self._data.columns.get_level_values("variable") == var]
            grouped = block.groupby(day)
            agg = grouped.agg(MeteoVariable.parse(var).daily_agg)
            agg = agg.where(grouped.count() >= min_hours)
            pieces.append(agg)
        out = pd.concat(pieces, axis=1)
        if self._period is not None:
            out = out.loc[pd.Timestamp(self._period[0]):pd.Timestamp(self._period[1])]
        out = out.dropna(how="all")
        return MarketDataContainer(out, self._locations, how, self._period)

    def weighted_average(self, weights: Mapping[str, float] | pd.Series, variable: str | None = None,
                         model: str | None = None, normalise: bool = True, name: str | None = None) -> pd.Series:
        """Weighted index across locations, e.g. a France temperature index from station ratios.

        A timestamp where any weighted location is missing is NaN, so the index never silently changes
        composition. Weights are divided by their sum when ``normalise`` is True.
        """
        w = pd.Series(weights, dtype="float64")
        if (w < 0).any():
            raise ValueError("Weights must be non-negative.")
        if normalise:
            w = w / w.sum()
        frame = self._data.loc[:, self._mask(list(w.index), variable, model)]
        combos = set(zip(frame.columns.get_level_values("variable"), frame.columns.get_level_values("model")))
        if len(combos) != 1:
            raise KeyError(f"Pick one variable and one model, the selection has {sorted(combos)}.")
        frame = frame.droplevel(["variable", "model"], axis=1)[w.index]
        index = frame.mul(w, axis=1).sum(axis=1, min_count=len(w)).where(frame.notna().all(axis=1))
        (var, mdl), = combos
        index.name = name or f"index|{var}@{mdl}"
        return index

    # ---- combination & export --------------------------------------------------------------------------------
    @classmethod
    def concat(cls, containers: Iterable["MarketDataContainer"]) -> "MarketDataContainer":
        """Join containers of the same frequency side by side (new locations or endpoints)."""
        containers = list(containers)
        if not containers:
            raise ValueError("Nothing to concatenate.")
        freqs = {c.frequency for c in containers}
        if len(freqs) != 1:
            raise ValueError(f"Cannot mix frequencies {sorted(f.value for f in freqs)}.")
        locs: dict[str, Location] = {}
        for c in containers:
            for n, l in c.locations.items():
                if n in locs and locs[n] != l:
                    raise ValueError(f"Location {n!r} has two different coordinates.")
                locs[n] = l
        data = pd.concat([c._data for c in containers], axis=1)
        periods = [c.period for c in containers if c.period]
        period = (min(p[0] for p in periods), max(p[1] for p in periods)) if periods else None
        return cls(data, locs, freqs.pop(), period)

    def __or__(self, other: "MarketDataContainer") -> "MarketDataContainer":
        return MarketDataContainer.concat([self, other])

    def to_long(self) -> pd.DataFrame:
        """Tidy DataFrame: one row per (time, location, variable, model)."""
        long = self._data.stack(list(LEVELS), future_stack=True).rename("value").reset_index()
        return long.dropna(subset=["value"]).reset_index(drop=True)

    def summary(self) -> pd.DataFrame:
        """One row per series: first/last valid timestamp, count, missing, mean, min, max and unit."""
        d = self._data
        out = pd.DataFrame({
            "first": d.apply(pd.Series.first_valid_index),
            "last": d.apply(pd.Series.last_valid_index),
            "count": d.count(),
            "missing": d.isna().sum(),
            "mean": d.mean(),
            "min": d.min(),
            "max": d.max(),
        })
        out["unit"] = [MeteoVariable.parse(v).unit for v in d.columns.get_level_values("variable")]
        return out

    def to_parquet(self, path: str | Path) -> Path:
        """Save data and metadata (frequency, period, coordinates) in one parquet file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        long = self._data.stack(list(LEVELS), future_stack=True).rename("value").reset_index()
        long.attrs = {}
        table_meta = {
            "frequency": self._frequency.value,
            "period": [str(p) for p in self._period] if self._period else None,
            "locations": {n: [l.lon, l.lat] for n, l in self._locations.items()},
            "columns": [list(c) for c in self._data.columns],
        }
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.Table.from_pandas(long, preserve_index=False)
        meta = dict(table.schema.metadata or {})
        meta[b"weather_derivatives"] = json.dumps(table_meta).encode()
        pq.write_table(table.replace_schema_metadata(meta), path)
        return path

    @classmethod
    def from_parquet(cls, path: str | Path) -> "MarketDataContainer":
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        meta = json.loads(table.schema.metadata[b"weather_derivatives"])
        long = table.to_pandas()
        index_col = long.columns[0]
        wide = long.pivot_table(index=index_col, columns=list(LEVELS), values="value", aggfunc="first", dropna=False)
        wide = wide.reindex(columns=pd.MultiIndex.from_tuples([tuple(c) for c in meta["columns"]], names=list(LEVELS)))
        period = tuple(meta["period"]) if meta["period"] else None
        return cls(wide, {n: Location(n, *xy) for n, xy in meta["locations"].items()}, meta["frequency"], period)

    # ---- internals -------------------------------------------------------------------------------------------
    def _new(self, data: pd.DataFrame) -> "MarketDataContainer":
        names = set(data.columns.get_level_values("location"))
        return MarketDataContainer(data, {n: l for n, l in self._locations.items() if n in names},
                                   self._frequency, self._period)
