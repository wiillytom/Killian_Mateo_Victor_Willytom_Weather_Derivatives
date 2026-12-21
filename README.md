# Killian_Mateo_Willytom_Weather_Derivatives

Pricing of weather derivatives on French temperature and wind indices (Part 1, vanilla options) and of
temperature × gas-price quanto derivatives (Part 2), using burn analysis and a bootstrap Monte-Carlo.
The full brief is in [`WeatherDerivatives/ProjectGuide.docx`](WeatherDerivatives/ProjectGuide.docx).

> **Status:** the data layer (guide question 1) is written, see [Querying weather data](#querying-weather-data).
> The rest of the architecture below is the target structure.

---

## 1. Project scope

| Part | Inputs | Deliverables |
|---|---|---|
| **Data** | Open-Meteo historical archive API (`temperature_2m`, `wind_speed_100m`), 39 gas weather stations with consumption ratios, 12 wind stations with generation shares, PEG spot prices from 2015 to 2025 | Clean hourly, daily (`d24`) and gas-day series |
| **Part 1: vanilla options** | France temperature index, France wind index | Q1 call on the HDD vector (days with T < 5°C), K = 30 and 35 days, N = 1000 €. Yearly wind put with its strike solved so it pays in 3 of the past 10 years, N = 500k. `vanilla_weather_derivatives` class |
| **Part 2: quanto options** | Temperature index plus PEG spot prices | Winter (Q4–Q1) and summer (Q2–Q3) quantos, N = 10k, daily strikes optimised to a target premium, priced by burn analysis and by bootstrap Monte-Carlo. `quanto_weather_derivatives` class |

Pricing rule used throughout (burn analysis):

```
Price = X̄ + k · σ_X        with k = 0.2 by default
X̄    = mean of historical payoffs
σ_X  = standard deviation of historical payoffs (ddof = 1)
```

### Input files

| File | Content |
|---|---|
| `weather_stations_coordinates_2020.xlsx` | Météo-France stations: name, code, 2020 ratio (%), longitude, latitude. Two title rows sit above the header. |
| `french_wind_power_distribution.xlsx` | Region, primary station, station code, installed capacity (GW), national generation share (%). Two title rows sit above the header. |
| `peg_spot.csv` | `;`-separated. Columns are `Timestamp` and the PEG spot price. Daily from 2014-12-31 to 2025-12-30, with timestamps at `23:00`, which looks like UTC for local midnight. |

---

## Querying weather data

The data layer answers guide question 1. It has three pieces in `src/weather_derivatives/data/`:

| Piece | File | Role |
|---|---|---|
| `MeteoVariable`, `WeatherModel`, `Endpoint`, `Aggregation` | `endpoints.py` | What can be queried. `Endpoint` lists every *variable x model* pair, e.g. `Endpoint.TEMPERATURE_2M_ERA5`. |
| `DataSource` | `source.py` | Queries the Open-Meteo archive: batching, UTC, m/s wind, retries on rate limits, parquet cache in `data/cache/`. |
| `MarketDataContainer` | `container.py` | Immutable datastore. Columns are `(location, variable, model)`, index is UTC hours or dates. |

```python
from weather_derivatives import DataSource, Endpoint, MeteoVariable, WeatherModel

src = DataSource()                                   # cache on by default, DataSource(cache=False) to disable
pts = {"Paris": [2.349014, 48.864716], "Marseille": [5.36978, 43.296482]}   # [lon, lat]

# 1. by endpoint
c = src.query(pts, "2015-01-01", "2025-12-31",
              [Endpoint.TEMPERATURE_2M_BEST_MATCH, Endpoint.WIND_SPEED_100M_BEST_MATCH])

# 2. or by variables x models (strings work everywhere, old names like "windspeed_100m" too)
c = src.query(pts, "2015-01-01", "2025-12-31", variables=["temperature_2m"], models=["era5", "best_match"])

c                                    # summary: frequency, period, locations, endpoints, missing values
gas = c.aggregate("gasday")          # 06:00 -> 06:00 Europe/Paris, labelled by start date ("d24" = calendar day)
gas.series("Paris", "temperature_2m", "era5")        # one pd.Series
gas.to_frame(variable="temperature_2m")              # wide DataFrame, constant column levels dropped
gas["Paris"]                                         # sub-container
gas.weighted_average({"Paris": 0.7, "Marseille": 0.3}, "temperature_2m", "era5")   # France index
c.summary(); c.to_long(); c.to_parquet("data/temp.parquet")

Endpoint.for_variable(MeteoVariable.WIND_SPEED_100M)   # every model with 100 m wind
Endpoint.for_model(WeatherModel.CERRA)
```

The guide's own functions are in `data/api.py` with its exact signatures and return DataFrames:
`get_histo_weather_point(lon, lat, sd, ed, meteovar, aggregate, models)` and
`get_histo_weather_multi_points(pts, sd, ed, meteovar, aggregate, models)`.

Conventions:
- Data are requested in UTC with one extra day on each side, so the first and last local days are complete.
- A day with fewer than 23 valid hours is NaN, so DST days (23 or 25 hours) are kept.
- Temperature and wind are averaged over the day, precipitation is summed.
- Wind is in m/s. The API default is km/h, which would break the 8 and 10 m/s thresholds.
- A model is checked against its coverage before querying (ECMWF IFS starts in 2017, CERRA stops in June 2021).

Tests (no network): `pytest tests/test_data.py`.

---

## 2. Architecture

The two classes the guide requires (`vanilla_weather_derivatives` and `quanto_weather_derivatives`) are thin
**facades**. Behind them sit small, swappable components with one responsibility each.

### 2.1 Layers and dependency rule

```
┌──────────────────────────────────────────────────────────┐
│ notebooks/            answer the guide's questions       │
├──────────────────────────────────────────────────────────┤
│ products/   Facades: vanilla_weather_derivatives,        │
│             quanto_weather_derivatives (wiring only)     │
├───────────────────────┬──────────────────────────────────┤
│ pricing/  engines,    │ transforms/  aggregation, index, │
│ strike solvers,       │ detrend, climatology, events     │
│ price normalisers     │                                  │
├───────────────────────┴──────────────────────────────────┤
│ data/       sources (API, CSV, Excel), cache             │
├──────────────────────────────────────────────────────────┤
│ domain/     pure value objects: Station, Period, Payoff, │
│             Contract, MarketData, PricingResult          │
└──────────────────────────────────────────────────────────┘
```

- Dependencies only point **down**.
- `domain/` imports nothing from the project and does no I/O.
- Only `data/` touches the network or disk.
- Pricing never knows where the data came from, so it can be tested on synthetic series.
- Notebooks only tell the story and answer the guide's questions. All logic lives in `src/`.

### 2.2 Data flow

```
Open-Meteo ──► OpenMeteoSource ──► CachedWeatherSource ──► data/cache/*.parquet
                        │ hourly per station (UTC)
                        ▼
station xlsx ─► StationRepository ─► WeightedIndexBuilder (weights = ratio / Σratio)
                        │ hourly France index
                        ▼
              Aggregator (Daily24 | GasDay) ──► Detrender (optional)
                        │ daily index
          ┌─────────────┴──────────────┐
          ▼                            ▼
  VanillaContract               QuantoContract  ◄── PEG prices ─► PriceNormaliser
  (ThresholdEvent + Call/Put)   (temp leg × price leg)
          └─────────────┬──────────────┘
                        ▼  year × month contribution table
           PricingEngine (BurnAnalysis | Bootstrap)  ◄── StrikeSolver
                        ▼
                  PricingResult
```

### 2.3 Repository layout

```
Killian_Mateo_Willytom_Weather_Derivatives/
├── pyproject.toml            # pandas, numpy, scipy, requests, openpyxl, matplotlib, pyarrow
├── data/
│   ├── raw/                  # the 3 provided input files
│   └── cache/                # parquet cache of API pulls (gitignored)
├── src/weather_derivatives/
│   ├── config.py             # API URL, paths, GAS_DAY_START = 6, TZ = "Europe/Paris"
│   ├── domain/
│   │   ├── location.py       # Location, Station            (frozen dataclasses)
│   │   ├── variables.py      # MeteoVariable enum           (API name + daily agg func)
│   │   ├── periods.py        # Period ABC: Quarter, FullYear, Winter, Summer
│   │   ├── payoffs.py        # Payoff ABC: Call, Put        (vectorised, scalar or daily K)
│   │   ├── contracts.py      # WeatherContract ABC: VanillaContract, QuantoContract
│   │   ├── market_data.py    # MarketData                   (aligned daily index + prices)
│   │   └── results.py        # PricingResult
│   ├── data/
│   │   ├── sources.py        # WeatherSource Protocol, OpenMeteoSource, InMemorySource
│   │   ├── cache.py          # CachedWeatherSource          (Decorator)
│   │   ├── stations.py       # StationRepository.gas_stations(), .wind_stations()
│   │   ├── prices.py         # load_peg_spot() → DataFrame[datetime, price]
│   │   └── api.py            # get_histo_weather_point / _multi_points (guide-mandated names)
│   ├── transforms/
│   │   ├── aggregation.py    # Aggregator Strategy: Hourly, Daily24, GasDay + registry
│   │   ├── index.py          # WeightedIndexBuilder         (Builder)
│   │   ├── detrend.py        # Detrender Strategy: NoDetrend, LinearTrend
│   │   ├── climatology.py    # day-of-year normals
│   │   └── events.py         # ThresholdEvent               (HDD vector, wind vector)
│   ├── pricing/
│   │   ├── engines.py        # PricingEngine ABC: BurnAnalysisEngine, BootstrapEngine
│   │   ├── strikes.py        # StrikeSolver Strategy: FixedStrike, HitRateSolver, TargetPremiumSolver
│   │   ├── schedules.py      # StrikeSchedule: Constant, ClimatologyOffset (daily strikes)
│   │   └── normalisation.py  # PriceNormaliser Strategy: Raw, RollingMean, YearlyRebase
│   ├── products/
│   │   ├── vanilla.py        # vanilla_weather_derivatives  (Facade)
│   │   └── quanto.py         # quanto_weather_derivatives   (Facade)
│   └── viz/plots.py
├── notebooks/
│   ├── 01_vanilla.ipynb      # Part 1 questions
│   └── 02_quanto.ipynb       # Part 2 questions
└── tests/                    # unit tests on synthetic data, no network
```

### 2.4 Design patterns

| Pattern | Where | What it solves |
|---|---|---|
| **Value Object** | `Station`, `Period`, `Payoff`, `PricingResult` | Immutable, hashable and self-validating. Can be cache keys and are safe to share. |
| **Strategy** | `Aggregator`, `Detrender`, `PricingEngine`, `StrikeSolver`, `PriceNormaliser` | Every "either/or" in the guide (d24 or gasday, burn or bootstrap, fixed or optimised strike, how to handle price jumps) is a swappable object instead of an `if` chain. |
| **Template Method** | `WeatherContract.contributions()`, `PricingEngine.price()` | The shared algorithm lives in the base class. Subclasses fill one hook each (`_daily_contribution`, `_simulate`). |
| **Decorator** | `CachedWeatherSource(OpenMeteoSource())` | Caching is added without touching the HTTP client. A retry or rate-limit decorator can be stacked the same way. |
| **Builder** | `WeightedIndexBuilder` | Assembles stations, weights, variable, aggregator and detrender step by step, and checks that the weights are normalised. |
| **Repository** | `StationRepository` | Hides the Excel layout (title rows, `%` columns) and returns `list[Station]`. |
| **Factory Method** | `vanilla_weather_derivatives.from_gas_stations(...)`, `Aggregator.from_name("gasday")` | One-line construction for the notebooks while keeping full dependency injection. |
| **Prototype** (light) | `contract.with_strike(...)` via `dataclasses.replace` | Lets strike solvers reprice many variants of the same contract cheaply. |
| **Facade** | `vanilla_weather_derivatives`, `quanto_weather_derivatives` | Keeps the API the guide asks for while the internals stay decoupled. |

Deliberately **not** used:
- **Singleton:** the cache is passed in explicitly.
- **Observer:** nothing in this project reacts to events.
- **Abstract Factory:** there is only one product family.

Use `typing.Protocol` for structural interfaces with no shared code (`WeatherSource`, `StrikeSolver`).
Use `abc.ABC` where the base class carries shared logic (`Payoff`, `WeatherContract`, `PricingEngine`).

---

## 3. Core abstractions

### 3.1 Domain

```python
# domain/periods.py
class Period(ABC):
    months: tuple[int, ...]
    def mask(self, idx: pd.DatetimeIndex) -> np.ndarray:
        return idx.month.isin(self.months)
    def season_year(self, idx: pd.DatetimeIndex) -> np.ndarray:
        return idx.year                     # Winter overrides: Q4 of Y-1 counts as season Y

class Quarter(Period): ...                  # Quarter(1)
class FullYear(Period): ...
class Winter(Period):  months = (10, 11, 12, 1, 2, 3)
class Summer(Period):  months = (4, 5, 6, 7, 8, 9)
```

```python
# domain/payoffs.py: vectorised, K can be a scalar or a daily Series
@dataclass(frozen=True)
class Call(Payoff):
    strike: float | pd.Series
    def __call__(self, x): return np.maximum(x - self.strike, 0.0)

@dataclass(frozen=True)
class Put(Payoff):
    strike: float | pd.Series
    def __call__(self, x): return np.maximum(self.strike - x, 0.0)
```

The same `Call` and `Put` serve both parts:
- **Vanilla:** `Call(K)` on the seasonal HDD count.
- **Winter quanto:** `Put(K_T)` on temperature times `Call(K_P)` on price.
- **Summer quanto:** `Call(K_T)` times `Put(K_P)`.

### 3.2 Contracts: one interface for both products

Every contract splits into a **year × month table of contributions** plus a **`settle` function** that turns one
season's months into a payoff. Burn analysis and bootstrap both work on that table and never need to know which
product they are pricing.

```python
# domain/contracts.py
class WeatherContract(ABC):
    period: Period
    notional: float

    def contributions(self, data: MarketData) -> pd.DataFrame:      # Template Method
        daily = self._daily_contribution(data)                       # hook
        daily = daily[self.period.mask(daily.index)]
        key = [self.period.season_year(daily.index), daily.index.month]
        return daily.groupby(key).sum().unstack()                    # rows = years, cols = months

    @abstractmethod
    def _daily_contribution(self, data: MarketData) -> pd.Series: ...
    @abstractmethod
    def settle(self, monthly: np.ndarray) -> np.ndarray: ...         # (n_seasons, n_months) → (n_seasons,)
    def with_strike(self, **kw) -> "WeatherContract":
        return dataclasses.replace(self, **kw)

@dataclass(frozen=True)
class VanillaContract(WeatherContract):
    event: ThresholdEvent          # e.g. T < 5°C → 1/0
    payoff: Payoff                 # Call(30) on the season total
    def _daily_contribution(self, d): return self.event(d.index)     # daily 0/1
    def settle(self, m):            return self.notional * self.payoff(m.sum(axis=1))

@dataclass(frozen=True)
class QuantoContract(WeatherContract):
    temp_leg: Payoff               # Put(K_T schedule) in winter
    price_leg: Payoff              # Call(K_P schedule) in winter
    def _daily_contribution(self, d):
        return self.notional * self.temp_leg(d.index) * self.price_leg(d.price)
    def settle(self, m):            return m.sum(axis=1)             # additive
```

This also gives the vanilla options a bootstrap price for free. The engine resamples monthly HDD counts, and
`settle` applies the non-linear payoff to the resampled total.

### 3.3 Pricing engines (Strategy + Template Method)

```python
class PricingEngine(ABC):
    def __init__(self, vol_factor: float = 0.2): self._vol_factor = vol_factor
    def price(self, contract: WeatherContract, data: MarketData) -> PricingResult:
        table = contract.contributions(data)
        payoffs = self._simulate(contract, table)                    # hook
        return PricingResult(
            price=payoffs.mean() + self._vol_factor * payoffs.std(ddof=1),
            mean=payoffs.mean(), std=payoffs.std(ddof=1),
            historical=pd.Series(contract.settle(table.values), index=table.index),
            n_samples=len(payoffs),
        )
    @abstractmethod
    def _simulate(self, contract, table) -> np.ndarray: ...

class BurnAnalysisEngine(PricingEngine):
    def _simulate(self, c, t): return c.settle(t.values)

class BootstrapEngine(PricingEngine):
    def __init__(self, vol_factor=0.2, n_sims=10_000, seed=None): ...
    def _simulate(self, c, t):
        rows = self._rng.integers(0, len(t), size=(self.n_sims, t.shape[1]))  # one year drawn per month
        fake = t.values[rows, np.arange(t.shape[1])]
        return np.concatenate([c.settle(t.values), c.settle(fake)])          # real + fake years
```

The bootstrap assumes months are independent, as the guide accepts. This avoids specifying a
price/temperature correlation matrix, because each month keeps its realised joint price-temperature PnL.

### 3.4 Strike solvers and schedules

```python
class StrikeSolver(Protocol):
    def solve(self, make: Callable[[float], WeatherContract], data: MarketData) -> float: ...

class FixedStrike:          # returns the user's K unchanged
class HitRateSolver:        # target = 0.3 → quantile of the seasonal underlying (wind put)
class TargetPremiumSolver:  # engine + target premium → scipy.optimize.brentq on the parameter
```

```python
# pricing/schedules.py: 365 daily strikes from one parameter
@dataclass(frozen=True)
class ClimatologyOffset(StrikeSchedule):
    normals: pd.Series          # day-of-year climatology
    offset: float               # δ, the parameter the solver optimises
    sign: int = -1              # winter: normal − δ, summer: normal + δ
    def on(self, idx): return self.normals.reindex(idx.dayofyear).values + self.sign * self.offset
```

`make` is a closure such as `lambda δ: base.with_strike(temp_leg=Put(schedule.with_offset(δ)))`. The solver
does not know whether it is tuning a scalar K or a whole daily schedule. Optimising one offset δ instead of 365
independent strikes keeps the optimisation stable and easy to explain.

The price strike `K_P` is not optimised. As the guide says, only the weather leg is optimised, and `K_P` comes
from the chosen `PriceNormaliser` reference level.

### 3.5 Data layer (Protocol + Decorator)

```python
class WeatherSource(Protocol):
    def hourly(self, loc: Location, var: MeteoVariable, start: date, end: date) -> pd.Series: ...

class OpenMeteoSource:          # requests.Session, UTC index, raises on HTTP error
class CachedWeatherSource:      # wraps any WeatherSource; parquet in data/cache/
    def __init__(self, inner: WeatherSource, cache_dir: Path): ...
class InMemorySource:           # tests only, returns synthetic series
```

`data/api.py` keeps `get_histo_weather_point` and `get_histo_weather_multi_points` with the exact signatures
from the guide. They are thin wrappers over `CachedWeatherSource(OpenMeteoSource())` plus an `Aggregator`, so
the required functions exist while nothing else depends on them.

```python
get_histo_weather_multi_points(
    pts={"Paris": [2.349014, 48.864716], "Marseille": [5.36978, 43.296482]},
    sd="2018-01-01", ed="2023-08-01",
    meteovar=["windspeed_10m", "windspeed_100m"],
    aggregate=None,               # None | "d24" | "gasday"
    models=["best_match"],
)
```

Aggregation conventions:
- **`d24`:** convert to Europe/Paris time, then take the calendar-day mean.
- **`gasday`:** take the 06:00 → 06:00 local-time mean, by shifting the timestamp −6 h before grouping.
- **PEG prices:** converted with the same timezone handling, so prices line up with weather gas days.

### 3.6 Index building (Builder)

```python
index = (WeightedIndexBuilder(source)
         .stations(repo.gas_stations())         # weights = ratio / Σratio
         .variable(MeteoVariable.TEMPERATURE_2M)
         .between("2015-01-01", "2025-12-31")
         .aggregate(GasDay())                   # Strategy
         .detrend(LinearTrend(ref_year=2025))   # Strategy, NoDetrend() by default
         .build())                              # → pd.Series, daily
```

---

## 4. Public API (facades)

```python
class vanilla_weather_derivatives:
    def __init__(self, locations: dict[str, Station], NY: int = 10, vol_factor: float = 0.2,
                 source: WeatherSource | None = None, aggregator: Aggregator = GasDay()):
        self.locations, self.NY = locations, NY
        self.__vol_factor = vol_factor                         # private, as required
        self._source = source or CachedWeatherSource(OpenMeteoSource(), CACHE_DIR)
        self._aggregator = aggregator

    @classmethod
    def from_gas_stations(cls, path, **kw): ...             # Factory Method
    @classmethod
    def from_wind_stations(cls, path, **kw): ...

    def get_index(self, var: MeteoVariable, detrend: Detrender = NoDetrend()) -> pd.Series
    def price_call(self, strike, threshold, period, notional, below=True, engine=None) -> PricingResult
    def price_put(self, strike, threshold, period, notional, below=False, engine=None) -> PricingResult
    def price_optimized(self, kind, target_hit_rate, threshold, period, notional) -> PricingResult
    def realized_payoff(self, year, ...) -> float

    def _engine(self, engine):                               # default: burn with the private factor
        return engine or BurnAnalysisEngine(self.__vol_factor)
```

```python
class quanto_weather_derivatives:
    def __init__(self, temp_index: pd.Series, prices: pd.DataFrame,   # cols: datetime, price
                 season: Period, notional: float = 10_000, vol_factor: float = 0.2,
                 normaliser: PriceNormaliser = RollingMean(365)):
        self._data = MarketData.align(temp_index, normaliser(prices))   # gas-day aligned

    def optim_strikes(self, target_premium, engine: PricingEngine) -> pd.Series   # daily K_T
    def burn_price(self, strikes=None) -> PricingResult
    def bootstrap_price(self, strikes=None, n_sims=10_000, seed=0) -> PricingResult
```

The facades only build objects and delegate. They contain no maths.

---

## 5. Mapping the guide's questions to the code

| Guide question | How it is answered |
|---|---|
| What is temperature doing? Should we do anything about it? | Plot the index with `LinearTrend` fitted. Compare prices with `NoDetrend()` vs `LinearTrend()`. |
| HDD call price for K = 30 and 35 days | `price_call(strike=30, threshold=5, period=Quarter(1), notional=1000)`, then the same with `strike=35`. |
| Payoff in Q1 2025, was it worth it? | `realized_payoff(2025, ...)` vs the price computed on prior years. |
| Wind put paying in 3 of 10 years, N = 500k | `price_optimized("put", target_hit_rate=0.3, threshold=8 or 10, period=FullYear(), notional=500_000)` |
| Would it have paid off in 2026? | `realized_payoff(2026, ...)`, year-to-date only. |
| Plot PEG prices, what do you notice? | `viz.plots.price_history()`. Expect the 2021–22 crisis regime. |
| How to deal with price jumps year over year? | `PriceNormaliser` strategy. Compare `Raw()`, `RollingMean(365)` and `YearlyRebase()`. |
| Daily strikes from a target premium | `optim_strikes(target_premium, engine)` via `TargetPremiumSolver` + `ClimatologyOffset`. |
| Burn vs bootstrap price | `burn_price()` vs `bootstrap_price()`, both returning a `PricingResult`. |

---

## 6. Open questions

1. **Sample length.** "Last 10 complete years (2015–2025)" is actually 11 years. Do we use 2015–2024 to price
   and keep 2025 as the out-of-sample check for "payoff in Q1 25"?
2. **Wind vector definition.** The formula did not come through in the guide's text. The working assumption is
   `1` if the daily mean wind speed at 100 m is ≥ the threshold, so the put pays in years with too few
   productive wind days. Check this against the original document.
3. **Wind index wording.** The wind section of the guide says "single hourly temperature index", which looks
   like a copy-paste slip for a wind index.
4. **2026.** The year is incomplete, so "would it have paid off in 2026?" can only be answered year-to-date.
5. **Winter season year.** Q4 of Y−1 plus Q1 of Y is labelled season Y. This convention is applied everywhere
   through `Winter.season_year`.

---

## 7. Development

Everyone uses **Python 3.11**, pinned in `pyproject.toml` (`requires-python`) and `.python-version`.
Dependencies are managed with Poetry and locked in `poetry.lock`, so everyone gets the same package versions.

```bash
# One-time: install Python 3.11 and Poetry (with the export plugin)
uv python install 3.11                                  # or pyenv / python.org
uv tool install poetry --with poetry-plugin-export      # or: pipx install poetry && pipx inject poetry poetry-plugin-export

# Set up the project (creates .venv/ inside the repo, see poetry.toml)
poetry env use 3.11
poetry install               # main dependencies + dev group (pytest, ipykernel)
source .venv/bin/activate    # or prefix commands with `poetry run`
pytest
```

- **Adding a dependency:** run `poetry add <pkg>` (or `poetry add --group dev <pkg>`). Then regenerate
  `requirements.txt` and commit it together with `pyproject.toml` and `poetry.lock`:
  `poetry export -f requirements.txt --without-hashes --with dev -o requirements.txt`
- **After pulling** a change to `poetry.lock`, run `poetry install` again.
- **Without Poetry:** `python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && pip install -e .`
- **Notebooks:** select `.venv/bin/python` as the Jupyter kernel.

Testing approach:
- Each strategy has a unit test on synthetic data. For example, a constant 4°C series gives an HDD count equal
  to the number of Q1 days, and `BurnAnalysisEngine` on `[0, 0, 10]` gives `mean + 0.2·std`.
- `InMemorySource` means tests never hit the network.

Suggested split of work, with the interfaces above as the contract between members:
- `data/` and `transforms/`
- `pricing/` and `domain/`
- `products/` and the notebooks
