"""Weather derivatives pricing: vanilla and quanto options on French weather indices."""

from .data import (
    Aggregation,
    DataSource,
    Endpoint,
    MarketDataContainer,
    MeteoVariable,
    OpenMeteoError,
    WeatherModel,
    get_histo_weather_multi_points,
    get_histo_weather_point,
)
from .domain import Location

__all__ = [
    "Aggregation",
    "DataSource",
    "Endpoint",
    "Location",
    "MarketDataContainer",
    "MeteoVariable",
    "OpenMeteoError",
    "WeatherModel",
    "get_histo_weather_multi_points",
    "get_histo_weather_point",
]
