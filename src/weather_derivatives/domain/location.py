"""Named geographic points."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class Location:
    """A named grid point. ``lon`` comes first, as in the project guide's ``{"Paris": [lon, lat]}``."""

    name: str
    lon: float
    lat: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "lon", float(self.lon))
        object.__setattr__(self, "lat", float(self.lat))
        if not -180.0 <= self.lon <= 180.0:
            raise ValueError(f"{self.name}: longitude {self.lon} is outside [-180, 180].")
        if not -90.0 <= self.lat <= 90.0:
            raise ValueError(f"{self.name}: latitude {self.lat} is outside [-90, 90]. Did you swap lon and lat?")

    @property
    def coordinates(self) -> tuple[float, float]:
        return self.lon, self.lat


def as_locations(points: Any) -> dict[str, Location]:
    """Normalise anything location-like into ``{name: Location}``.

    Accepted: a ``Location``; an iterable of ``Location``; a mapping ``{name: (lon, lat)}`` or
    ``{name: Location}``; a DataFrame with ``name``, ``lon``/``longitude`` and ``lat``/``latitude`` columns.
    """
    if isinstance(points, Location):
        return {points.name: points}
    if hasattr(points, "columns"):  # DataFrame
        cols = {c.lower(): c for c in points.columns}
        lon = cols.get("lon") or cols.get("longitude")
        lat = cols.get("lat") or cols.get("latitude")
        name = cols.get("name") or cols.get("station")
        if not (lon and lat and name):
            raise ValueError("A locations DataFrame needs name, lon/longitude and lat/latitude columns.")
        return {str(r[name]): Location(str(r[name]), r[lon], r[lat]) for _, r in points.iterrows()}
    if isinstance(points, Mapping):
        out: dict[str, Location] = {}
        for name, value in points.items():
            if isinstance(value, Location):
                out[str(name)] = Location(str(name), value.lon, value.lat)
            elif isinstance(value, Mapping):
                out[str(name)] = Location(str(name), value["lon"], value["lat"])
            else:
                lon, lat = _pair(value)
                out[str(name)] = Location(str(name), lon, lat)
        return out
    if isinstance(points, Iterable) and not isinstance(points, (str, bytes)):
        out = {}
        for p in points:
            if not isinstance(p, Location):
                raise TypeError(f"Expected Location objects, got {type(p).__name__}.")
            out[p.name] = p
        return out
    raise TypeError(f"Cannot interpret {type(points).__name__} as locations.")


def _pair(value: Sequence[float]) -> tuple[float, float]:
    if len(value) != 2:
        raise ValueError(f"Expected [lon, lat], got {value!r}.")
    return float(value[0]), float(value[1])
