"""What can be queried: meteo variables, reanalysis models, their combinations and aggregations.

Three enums describe the Open-Meteo historical archive:

- :class:`MeteoVariable`: an hourly variable (``temperature_2m``, ``wind_speed_100m``...), with its unit
  and the function used to turn hours into a day (mean or sum).
- :class:`WeatherModel`: a reanalysis model (``best_match``, ``era5``...), with its resolution and coverage.
- :class:`Endpoint`: one queryable *variable x model* series, e.g. ``Endpoint.TEMPERATURE_2M_ERA5``.

:class:`Aggregation` lists the time aggregations (``hourly``, ``d24``, ``gasday``).

Every enum accepts plain strings through ``parse`` (``"windspeed_100m"``, ``"Temperature_2m"``,
``"temperature_2m@era5"``...), so user code can stay string-based where convenient.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum, StrEnum
from typing import Iterable


def _normalise(text: str) -> str:
    return str(text).strip().lower().replace("-", "_").replace(" ", "_")


# --------------------------------------------------------------------------------------------------------------
# Meteo variables
# --------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class VariableInfo:
    unit: str
    daily_agg: str  # pandas reduction used for d24 / gasday: "mean" or "sum"
    description: str


class MeteoVariable(StrEnum):
    """Hourly variables of the historical archive. The value is the API name."""

    TEMPERATURE_2M = "temperature_2m"
    DEW_POINT_2M = "dew_point_2m"
    RELATIVE_HUMIDITY_2M = "relative_humidity_2m"
    WIND_SPEED_10M = "wind_speed_10m"
    WIND_SPEED_100M = "wind_speed_100m"
    PRECIPITATION = "precipitation"
    SHORTWAVE_RADIATION = "shortwave_radiation"
    CLOUD_COVER = "cloud_cover"

    @property
    def info(self) -> VariableInfo:
        return _VARIABLE_INFO[self]

    @property
    def unit(self) -> str:
        return self.info.unit

    @property
    def daily_agg(self) -> str:
        return self.info.daily_agg

    @classmethod
    def parse(cls, value: "MeteoVariable | str") -> "MeteoVariable":
        """Accept a member, its API name, its member name or a legacy alias (``windspeed_100m``)."""
        if isinstance(value, cls):
            return value
        key = _normalise(value)
        key = _VARIABLE_ALIASES.get(key, key)
        for member in cls:
            if key in (member.value, member.name.lower()):
                return member
        raise ValueError(f"Unknown meteo variable {value!r}. Choose from {[m.value for m in cls]}.")


_VARIABLE_INFO: dict[MeteoVariable, VariableInfo] = {
    MeteoVariable.TEMPERATURE_2M: VariableInfo("°C", "mean", "Air temperature at 2 m"),
    MeteoVariable.DEW_POINT_2M: VariableInfo("°C", "mean", "Dew point at 2 m"),
    MeteoVariable.RELATIVE_HUMIDITY_2M: VariableInfo("%", "mean", "Relative humidity at 2 m"),
    MeteoVariable.WIND_SPEED_10M: VariableInfo("m/s", "mean", "Wind speed at 10 m"),
    MeteoVariable.WIND_SPEED_100M: VariableInfo("m/s", "mean", "Wind speed at 100 m"),
    MeteoVariable.PRECIPITATION: VariableInfo("mm", "sum", "Total precipitation of the preceding hour"),
    MeteoVariable.SHORTWAVE_RADIATION: VariableInfo("W/m²", "mean", "Shortwave solar radiation"),
    MeteoVariable.CLOUD_COVER: VariableInfo("%", "mean", "Total cloud cover"),
}

# Old Open-Meteo spellings (used in the project guide) and short names.
_VARIABLE_ALIASES = {
    "windspeed_10m": "wind_speed_10m",
    "windspeed_100m": "wind_speed_100m",
    "dewpoint_2m": "dew_point_2m",
    "relativehumidity_2m": "relative_humidity_2m",
    "cloudcover": "cloud_cover",
    "temperature": "temperature_2m",
    "t2m": "temperature_2m",
    "wind": "wind_speed_100m",
}


# --------------------------------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelInfo:
    resolution: str
    start: date
    end: date | None  # None: still updated
    description: str


class WeatherModel(StrEnum):
    """Reanalysis models of the historical archive. The value is the API name."""

    BEST_MATCH = "best_match"
    ERA5_SEAMLESS = "era5_seamless"
    ERA5 = "era5"
    ERA5_LAND = "era5_land"
    ERA5_ENSEMBLE = "era5_ensemble"
    CERRA = "cerra"
    ECMWF_IFS = "ecmwf_ifs"

    @property
    def info(self) -> ModelInfo:
        return _MODEL_INFO[self]

    def covers(self, start: date, end: date) -> bool:
        info = self.info
        return start >= info.start and (info.end is None or end <= info.end)

    @classmethod
    def parse(cls, value: "WeatherModel | str") -> "WeatherModel":
        if isinstance(value, cls):
            return value
        key = _normalise(value)
        for member in cls:
            if key in (member.value, member.name.lower()):
                return member
        raise ValueError(f"Unknown weather model {value!r}. Choose from {[m.value for m in cls]}.")


_MODEL_INFO: dict[WeatherModel, ModelInfo] = {
    WeatherModel.BEST_MATCH: ModelInfo("9-25 km", date(1940, 1, 1), None, "ECMWF IFS where available, else ERA5"),
    WeatherModel.ERA5_SEAMLESS: ModelInfo("10-25 km", date(1940, 1, 1), None, "ERA5 and ERA5-Land combined"),
    WeatherModel.ERA5: ModelInfo("25 km", date(1940, 1, 1), None, "ECMWF ERA5 reanalysis"),
    WeatherModel.ERA5_LAND: ModelInfo("10 km", date(1950, 1, 1), None, "ERA5-Land (no 100 m wind)"),
    WeatherModel.ERA5_ENSEMBLE: ModelInfo("0.5°", date(1940, 1, 1), None, "ERA5 ensemble, 3-hourly"),
    WeatherModel.CERRA: ModelInfo("5 km", date(1985, 1, 1), date(2021, 6, 30), "Copernicus regional, Europe only"),
    WeatherModel.ECMWF_IFS: ModelInfo("9 km", date(2017, 1, 1), None, "ECMWF IFS analysis"),
}


# --------------------------------------------------------------------------------------------------------------
# Endpoints: one queryable (variable, model) series
# --------------------------------------------------------------------------------------------------------------
class Endpoint(Enum):
    """Every queryable *variable x model* combination.

    >>> Endpoint.TEMPERATURE_2M_ERA5.variable, Endpoint.TEMPERATURE_2M_ERA5.model
    (<MeteoVariable.TEMPERATURE_2M: 'temperature_2m'>, <WeatherModel.ERA5: 'era5'>)
    >>> Endpoint.get("windspeed_100m", "best_match")
    <Endpoint.WIND_SPEED_100M_BEST_MATCH: ...>
    >>> Endpoint.for_variable(MeteoVariable.WIND_SPEED_100M)   # all models with 100 m wind
    """

    # temperature_2m
    TEMPERATURE_2M_BEST_MATCH = (MeteoVariable.TEMPERATURE_2M, WeatherModel.BEST_MATCH)
    TEMPERATURE_2M_ERA5_SEAMLESS = (MeteoVariable.TEMPERATURE_2M, WeatherModel.ERA5_SEAMLESS)
    TEMPERATURE_2M_ERA5 = (MeteoVariable.TEMPERATURE_2M, WeatherModel.ERA5)
    TEMPERATURE_2M_ERA5_LAND = (MeteoVariable.TEMPERATURE_2M, WeatherModel.ERA5_LAND)
    TEMPERATURE_2M_ERA5_ENSEMBLE = (MeteoVariable.TEMPERATURE_2M, WeatherModel.ERA5_ENSEMBLE)
    TEMPERATURE_2M_CERRA = (MeteoVariable.TEMPERATURE_2M, WeatherModel.CERRA)
    TEMPERATURE_2M_ECMWF_IFS = (MeteoVariable.TEMPERATURE_2M, WeatherModel.ECMWF_IFS)
    # dew_point_2m
    DEW_POINT_2M_BEST_MATCH = (MeteoVariable.DEW_POINT_2M, WeatherModel.BEST_MATCH)
    DEW_POINT_2M_ERA5_SEAMLESS = (MeteoVariable.DEW_POINT_2M, WeatherModel.ERA5_SEAMLESS)
    DEW_POINT_2M_ERA5 = (MeteoVariable.DEW_POINT_2M, WeatherModel.ERA5)
    DEW_POINT_2M_ERA5_LAND = (MeteoVariable.DEW_POINT_2M, WeatherModel.ERA5_LAND)
    DEW_POINT_2M_ERA5_ENSEMBLE = (MeteoVariable.DEW_POINT_2M, WeatherModel.ERA5_ENSEMBLE)
    DEW_POINT_2M_CERRA = (MeteoVariable.DEW_POINT_2M, WeatherModel.CERRA)
    DEW_POINT_2M_ECMWF_IFS = (MeteoVariable.DEW_POINT_2M, WeatherModel.ECMWF_IFS)
    # relative_humidity_2m
    RELATIVE_HUMIDITY_2M_BEST_MATCH = (MeteoVariable.RELATIVE_HUMIDITY_2M, WeatherModel.BEST_MATCH)
    RELATIVE_HUMIDITY_2M_ERA5_SEAMLESS = (MeteoVariable.RELATIVE_HUMIDITY_2M, WeatherModel.ERA5_SEAMLESS)
    RELATIVE_HUMIDITY_2M_ERA5 = (MeteoVariable.RELATIVE_HUMIDITY_2M, WeatherModel.ERA5)
    RELATIVE_HUMIDITY_2M_ERA5_LAND = (MeteoVariable.RELATIVE_HUMIDITY_2M, WeatherModel.ERA5_LAND)
    RELATIVE_HUMIDITY_2M_ERA5_ENSEMBLE = (MeteoVariable.RELATIVE_HUMIDITY_2M, WeatherModel.ERA5_ENSEMBLE)
    RELATIVE_HUMIDITY_2M_CERRA = (MeteoVariable.RELATIVE_HUMIDITY_2M, WeatherModel.CERRA)
    RELATIVE_HUMIDITY_2M_ECMWF_IFS = (MeteoVariable.RELATIVE_HUMIDITY_2M, WeatherModel.ECMWF_IFS)
    # wind_speed_10m
    WIND_SPEED_10M_BEST_MATCH = (MeteoVariable.WIND_SPEED_10M, WeatherModel.BEST_MATCH)
    WIND_SPEED_10M_ERA5_SEAMLESS = (MeteoVariable.WIND_SPEED_10M, WeatherModel.ERA5_SEAMLESS)
    WIND_SPEED_10M_ERA5 = (MeteoVariable.WIND_SPEED_10M, WeatherModel.ERA5)
    WIND_SPEED_10M_ERA5_LAND = (MeteoVariable.WIND_SPEED_10M, WeatherModel.ERA5_LAND)
    WIND_SPEED_10M_ERA5_ENSEMBLE = (MeteoVariable.WIND_SPEED_10M, WeatherModel.ERA5_ENSEMBLE)
    WIND_SPEED_10M_CERRA = (MeteoVariable.WIND_SPEED_10M, WeatherModel.CERRA)
    WIND_SPEED_10M_ECMWF_IFS = (MeteoVariable.WIND_SPEED_10M, WeatherModel.ECMWF_IFS)
    # wind_speed_100m
    WIND_SPEED_100M_BEST_MATCH = (MeteoVariable.WIND_SPEED_100M, WeatherModel.BEST_MATCH)
    WIND_SPEED_100M_ERA5_SEAMLESS = (MeteoVariable.WIND_SPEED_100M, WeatherModel.ERA5_SEAMLESS)
    WIND_SPEED_100M_ERA5 = (MeteoVariable.WIND_SPEED_100M, WeatherModel.ERA5)
    WIND_SPEED_100M_ERA5_ENSEMBLE = (MeteoVariable.WIND_SPEED_100M, WeatherModel.ERA5_ENSEMBLE)
    WIND_SPEED_100M_CERRA = (MeteoVariable.WIND_SPEED_100M, WeatherModel.CERRA)
    WIND_SPEED_100M_ECMWF_IFS = (MeteoVariable.WIND_SPEED_100M, WeatherModel.ECMWF_IFS)
    # precipitation
    PRECIPITATION_BEST_MATCH = (MeteoVariable.PRECIPITATION, WeatherModel.BEST_MATCH)
    PRECIPITATION_ERA5_SEAMLESS = (MeteoVariable.PRECIPITATION, WeatherModel.ERA5_SEAMLESS)
    PRECIPITATION_ERA5 = (MeteoVariable.PRECIPITATION, WeatherModel.ERA5)
    PRECIPITATION_ERA5_LAND = (MeteoVariable.PRECIPITATION, WeatherModel.ERA5_LAND)
    PRECIPITATION_ERA5_ENSEMBLE = (MeteoVariable.PRECIPITATION, WeatherModel.ERA5_ENSEMBLE)
    PRECIPITATION_CERRA = (MeteoVariable.PRECIPITATION, WeatherModel.CERRA)
    PRECIPITATION_ECMWF_IFS = (MeteoVariable.PRECIPITATION, WeatherModel.ECMWF_IFS)
    # shortwave_radiation
    SHORTWAVE_RADIATION_BEST_MATCH = (MeteoVariable.SHORTWAVE_RADIATION, WeatherModel.BEST_MATCH)
    SHORTWAVE_RADIATION_ERA5_SEAMLESS = (MeteoVariable.SHORTWAVE_RADIATION, WeatherModel.ERA5_SEAMLESS)
    SHORTWAVE_RADIATION_ERA5 = (MeteoVariable.SHORTWAVE_RADIATION, WeatherModel.ERA5)
    SHORTWAVE_RADIATION_ERA5_LAND = (MeteoVariable.SHORTWAVE_RADIATION, WeatherModel.ERA5_LAND)
    SHORTWAVE_RADIATION_ERA5_ENSEMBLE = (MeteoVariable.SHORTWAVE_RADIATION, WeatherModel.ERA5_ENSEMBLE)
    SHORTWAVE_RADIATION_CERRA = (MeteoVariable.SHORTWAVE_RADIATION, WeatherModel.CERRA)
    SHORTWAVE_RADIATION_ECMWF_IFS = (MeteoVariable.SHORTWAVE_RADIATION, WeatherModel.ECMWF_IFS)
    # cloud_cover
    CLOUD_COVER_BEST_MATCH = (MeteoVariable.CLOUD_COVER, WeatherModel.BEST_MATCH)
    CLOUD_COVER_ERA5_SEAMLESS = (MeteoVariable.CLOUD_COVER, WeatherModel.ERA5_SEAMLESS)
    CLOUD_COVER_ERA5 = (MeteoVariable.CLOUD_COVER, WeatherModel.ERA5)
    CLOUD_COVER_ERA5_LAND = (MeteoVariable.CLOUD_COVER, WeatherModel.ERA5_LAND)
    CLOUD_COVER_ERA5_ENSEMBLE = (MeteoVariable.CLOUD_COVER, WeatherModel.ERA5_ENSEMBLE)
    CLOUD_COVER_CERRA = (MeteoVariable.CLOUD_COVER, WeatherModel.CERRA)
    CLOUD_COVER_ECMWF_IFS = (MeteoVariable.CLOUD_COVER, WeatherModel.ECMWF_IFS)

    def __init__(self, variable: MeteoVariable, model: WeatherModel) -> None:
        self.variable = variable
        self.model = model

    def __str__(self) -> str:
        return f"{self.variable.value}@{self.model.value}"

    # ---- lookups ---------------------------------------------------------------------------------------------
    @classmethod
    def get(cls, variable: MeteoVariable | str, model: WeatherModel | str = WeatherModel.BEST_MATCH) -> "Endpoint":
        var, mdl = MeteoVariable.parse(variable), WeatherModel.parse(model)
        try:
            return cls((var, mdl))
        except ValueError:
            raise ValueError(f"{var.value} is not available for model {mdl.value}.") from None

    @classmethod
    def parse(cls, value: "Endpoint | str | tuple") -> "Endpoint":
        """Accept a member, ``"temperature_2m@era5"``, ``"TEMPERATURE_2M_ERA5"``, ``(var, model)`` or a bare
        variable name (best_match model)."""
        if isinstance(value, cls):
            return value
        if isinstance(value, tuple):
            return cls.get(*value)
        text = str(value).strip()
        if "@" in text:
            var, mdl = text.split("@", 1)
            return cls.get(var, mdl)
        if text.upper() in cls.__members__:
            return cls[text.upper()]
        return cls.get(text)

    @classmethod
    def for_variable(cls, variable: MeteoVariable | str) -> list["Endpoint"]:
        var = MeteoVariable.parse(variable)
        return [e for e in cls if e.variable is var]

    @classmethod
    def for_model(cls, model: WeatherModel | str) -> list["Endpoint"]:
        mdl = WeatherModel.parse(model)
        return [e for e in cls if e.model is mdl]

    @classmethod
    def combine(
        cls,
        variables: Iterable[MeteoVariable | str] | MeteoVariable | str,
        models: Iterable[WeatherModel | str] | WeatherModel | str = WeatherModel.BEST_MATCH,
    ) -> list["Endpoint"]:
        """Cartesian product of variables and models, in order, without duplicates."""
        variables = [variables] if isinstance(variables, str) else list(variables)
        models = [models] if isinstance(models, str) else list(models)
        out: list[Endpoint] = []
        for m in models:
            for v in variables:
                e = cls.get(v, m)
                if e not in out:
                    out.append(e)
        return out


# --------------------------------------------------------------------------------------------------------------
# Time aggregation
# --------------------------------------------------------------------------------------------------------------
class Aggregation(StrEnum):
    """``hourly``: raw UTC hours. ``d24``: Europe/Paris calendar day. ``gasday``: 06:00 -> 06:00 Europe/Paris."""

    HOURLY = "hourly"
    D24 = "d24"
    GASDAY = "gasday"

    @classmethod
    def parse(cls, value: "Aggregation | str | None") -> "Aggregation":
        if value is None:
            return cls.HOURLY
        if isinstance(value, cls):
            return value
        key = _normalise(value).replace("_", "")
        aliases = {"h": "hourly", "hour": "hourly", "daily": "d24", "day": "d24", "gas": "gasday"}
        key = aliases.get(key, key)
        try:
            return cls(key)
        except ValueError:
            raise ValueError(f"Unknown aggregation {value!r}. Choose from None, 'd24' or 'gasday'.") from None
