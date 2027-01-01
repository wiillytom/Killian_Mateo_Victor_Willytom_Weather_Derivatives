"""
Quanto weather derivatives: payoff on a temperature index and the PEG gas price.
"""

from __future__ import annotations

import pandas as pd
import numpy as np

from .quanto_utils import SEASON_MONTHS, daily_normals, rebase_prices, reference_price, season_year, select_season
from ..pricing import BurnPrice, burn_price, call_payoff, put_payoff

DEFAULT_MONEYNESS = {"winter": 1.10, "summer": 0.90} 

def _season_start(season: str, year: int) -> pd.Timestamp:
    """
    First day of a season: 1 October of the year before (winter) or 1 April (summer)

    ARGS:
    season: str               ->    "winter" or "summer"
    year: int                 ->    Season year

    RETURNS:
    return: pd.Timestamp      ->    First day of the season
    """

    return pd.Timestamp(year - 1, 10, 1) if season == "winter" else pd.Timestamp(year, 4, 1)

class quanto_weather_derivatives:
    """
    Quanto on temperature and gas price, priced on past seasons
    Winter pays when it is cold and gas is expensive, summer when it is hot and gas is cheap

    The contract covers the season right after ``years``: range(2016, 2026) prices season 2026
    Temperature strikes depend on delta (distance to the normal), so delta is given to each method

    ATTRIBUTES:
    temperature: pd.Series       ->    Daily temperature indexed by date
    prices: pd.DataFrame         ->    Raw gas prices, columns "datetime" and "price"
    season: str                  ->    "winter" (Oct-Mar) or "summer" (Apr-Sep)
    years: range                 ->    Past season years used for pricing
    notional: float              ->    € per °C and per €/MWh
    vol_factor: float            ->    Weight of the standard deviation in the price
    moneyness: float | None      ->    Price strike / reference price, by default 1.10 (winter) or 0.90 (summer)
    target_level: float | None   ->    Price level of the contract, by default the reference of its season
    """

    def __init__(self, temperature: pd.Series, prices: pd.DataFrame, season: str, years: range,
                 notional: float = 10_000, vol_factor: float = 0.2, moneyness: float | None = None,
                 target_level: float | None = None):
        
        self.season = season
        self.years = years
        self.contract_year = years.stop
        self.notional = notional
        self.__vol_factor = vol_factor

        # Price leg: past prices brought to the level of the contract
        raw_price = prices.set_index("datetime")["price"]
        if target_level is None:
            reference = reference_price(raw_price, season)
            if self.contract_year not in reference.index:
                raise ValueError(f"No reference price for {season} {self.contract_year}: give target_level.")
            target_level = reference.loc[self.contract_year]
        self.price = rebase_prices(raw_price, season, years, target_level)
        self.moneyness = DEFAULT_MONEYNESS[season] if moneyness is None else moneyness
        self.price_strike = self.moneyness * target_level

        # Temperature leg: normals only use data known before the contract starts
        start = _season_start(season, self.contract_year)
        self.normals = daily_normals(temperature[temperature.index < start])
        self.temperature = select_season(temperature, season, years)

        if not self.temperature.index.equals(self.price.index):
            raise ValueError("Temperature and price must cover the same days.")

    def temperature_strikes(self, delta: float) -> pd.Series:
        """
        One temperature strike per day: normal - delta in winter, normal + delta in summer

        ARGS:
        delta: float           ->    Distance to the normal

        RETURNS:
        return: pd.Series      ->    Temperature strike of each day
        """

        sign = -1 if self.season == "winter" else 1
        index = self.temperature.index

        return pd.Series(self.normals.loc[index.dayofyear].to_numpy() + sign * delta, index=index)

    def daily_payoff(self, delta: float) -> pd.Series:
        """
        Daily payoff: notional * temperature leg * price leg

        ARGS:
        delta: float           ->    Distance to the normal

        RETURNS:
        return: pd.Series      ->    Payoff of each day
        """

        strikes = self.temperature_strikes(delta)

        if self.season == "winter":
            temp_leg = put_payoff(self.temperature, strikes, 1)
            price_leg = call_payoff(self.price, self.price_strike, 1)
        else:
            temp_leg = call_payoff(self.temperature, strikes, 1)
            price_leg = put_payoff(self.price, self.price_strike, 1)

        return self.notional * temp_leg * price_leg

    def monthly_table(self, delta: float) -> pd.DataFrame:
        """
        Sum the daily payoffs by season and month

        ARGS:
        delta: float              ->    Distance to the normal

        RETURNS:
        return: pd.DataFrame      ->    One row per season year, one column per month in season order
        """

        payoff = self.daily_payoff(delta)
        table = payoff.groupby([season_year(payoff.index), payoff.index.month]).sum().unstack()
        table = table[list(SEASON_MONTHS[self.season])]  # Oct to Mar, not Jan to Dec

        return table.rename_axis(index="season_year", columns="month")

    def burn_analysis(self, delta: float) -> BurnPrice:
        """
        Burn price on the past seasons: mean + vol_factor * standard deviation

        ARGS:
        delta: float           ->    Distance to the normal

        RETURNS:
        return: BurnPrice      ->    Mean, std and price of the season payoffs
        """

        return burn_price(self.monthly_table(delta).sum(axis=1), k=self.__vol_factor)

    def bootstrap_payoffs(self, delta: float, n_sims: int = 10_000, seed: int = 67) -> np.ndarray:
        """
        Fake season payoffs: each month is drawn from a random past year, then the months are summed
        Months are assumed independent, but each one keeps its realised temperature and price days

        ARGS:
        delta: float            ->    Distance to the normal
        n_sims: int             ->    Number of fake seasons
        seed: int               ->    Random seed, so the price can be reproduced

        RETURNS:
        return: np.ndarray      ->    Payoff of each fake season
        """

        table = self.monthly_table(delta).to_numpy()
        n_years, n_months = table.shape

        rng = np.random.default_rng(seed)
        drawn_years = rng.integers(0, n_years, size=(n_sims, n_months))  # One random year per month

        return table[drawn_years, np.arange(n_months)].sum(axis=1)

    def bootstrap(self, delta: float, n_sims: int = 10_000, seed: int = 67) -> BurnPrice:
        """
        Bootstrap Monte-Carlo price: same formula as the burn analysis, on real + fake seasons

        ARGS:
        delta: float           ->    Distance to the normal
        n_sims: int            ->    Number of fake seasons
        seed: int              ->    Random seed

        RETURNS:
        return: BurnPrice      ->    Mean, std and price of the real and fake season payoffs
        """

        real = self.monthly_table(delta).sum(axis=1)
        fake = self.bootstrap_payoffs(delta, n_sims, seed)

        return burn_price(np.concatenate([real, fake]), k=self.__vol_factor)