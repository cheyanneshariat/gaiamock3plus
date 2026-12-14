"""Offline scan geometry for tests of simulated measurement bookkeeping."""

import pytest
from astropy.table import Table

from gaiamock3plus import gaiamock
from gaiamock3plus.orbit_examples import forecast_scans


@pytest.fixture
def bundled_dr4_scans(monkeypatch):
    times, angles, factors = forecast_scans("north")
    table = Table({
        "scanAngle[rad]": angles,
        "parallaxFactorAlongScan": factors,
        "ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]": 2457936.875 + 365.25 * times,
    })

    def one_field(ra, dec, data_release):
        assert data_release == "dr4"
        return table.copy()

    monkeypatch.setattr(gaiamock, "get_gost_one_position", one_field)


@pytest.fixture
def original_dr4_scans(monkeypatch):
    """Preserve the forecast geometry of the original blend tests."""
    from pathlib import Path
    def lookup(ra, dec, data_release):
        assert data_release == "dr4"
        path = Path(__file__).parent / f"forecast_{ra:g}_{dec:g}.csv"
        return Table.read(path, format="ascii.csv")
    monkeypatch.setattr(gaiamock, "get_gost_one_position", lookup)
