"""Station file reader: header detection, Total row, types."""

from pathlib import Path

import pandas as pd
import pytest

from weather_derivatives.data.stations import GAS_STATIONS_FILE, load_gas_stations


def _write_sheet(path: Path, rows: list[list]) -> Path:
    width = max(len(r) for r in rows)
    pd.DataFrame([r + [None] * (width - len(r)) for r in rows]).to_excel(path, header=False, index=False)
    return path


HEADER = ["Weather Station Name", "Weather Station Code", "2020 Ratio (%)", "Longitude (°)", "Latitude (°)"]


def test_reads_table_below_title_and_drops_total(tmp_path):
    path = _write_sheet(tmp_path / "st.xlsx", [
        ["Some title"], ["Some subtitle"], [None],
        HEADER,
        ["PARIS", 75114001, 60.0, 2.33, 48.82],
        ["LYON", 69029001, 40.0, 4.95, 45.72],
        ["Total", None, 100.0, None, None],
    ])
    st = load_gas_stations(path)
    assert list(st.columns) == ["name", "code", "ratio", "lon", "lat"]
    assert st["name"].tolist() == ["PARIS", "LYON"]
    assert st["code"].tolist() == ["75114001", "69029001"]  # strings, no ".0"
    assert st["ratio"].sum() == pytest.approx(100.0)


def test_missing_column_is_an_error(tmp_path):
    path = _write_sheet(tmp_path / "bad.xlsx", [HEADER[:3], ["PARIS", 75114001, 100.0]])
    with pytest.raises(ValueError, match="not found"):
        load_gas_stations(path)


@pytest.mark.skipif(not GAS_STATIONS_FILE.exists(), reason="project input file not present")
def test_project_file():
    st = load_gas_stations()
    assert len(st) == 35
    assert st["ratio"].sum() == pytest.approx(100.0, abs=1e-4)
    assert st["lat"].between(41, 52).all() and st["lon"].between(-5, 10).all()  # mainland France
