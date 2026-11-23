import csv
from collections import defaultdict

import pytest

from src.build.build_db import build_regions
from src.config import REFERENCE_DIR, REGIONS_CSV, VA_COUNTY_EQUIVALENTS

# Counties the VAPDC directory lists under two PDCs; each is assigned to one by its metro area.
SHARED = {"51036", "51041", "51067", "51073", "51181"}


def rows() -> list[dict]:
    with REGIONS_CSV.open() as f:
        return list(csv.DictReader(f))


def test_each_locality_once():
    fips = [r["county_fips"] for r in rows()]
    assert len(fips) == VA_COUNTY_EQUIVALENTS
    assert len(set(fips)) == len(fips)
    assert all(len(f) == 5 and f.startswith("51") for f in fips)


def test_pdcs_and_regions_are_consistent():
    names, regions = defaultdict(set), defaultdict(set)
    for r in rows():
        names[r["pdc_number"]].add(r["pdc_name"])
        regions[r["pdc_number"]].add(r["region"])
    # VAPDC numbers its 21 commissions 1-19, 22 and 23.
    assert set(names) == {str(n) for n in [*range(1, 20), 22, 23]}
    assert all(len(v) == 1 for v in names.values())
    assert all(len(v) == 1 for v in regions.values())  # a PDC never splits across regions
    assert {r["region"] for r in rows()} == {
        "Northern Virginia", "Hampton Roads", "Richmond", "Southwest", "Shenandoah Valley", "Central",
        "Southside", "Chesapeake Bay",
    }


def test_only_shared_counties_carry_a_note():
    noted = {r["county_fips"] for r in rows() if r["note"]}
    assert noted == SHARED


@pytest.mark.skipif(not (REFERENCE_DIR / "va_zcta_county.csv").exists(), reason="reference files not built")
def test_matches_census_county_list():
    with (REFERENCE_DIR / "va_zcta_county.csv").open() as f:
        census = {(r["county_fips"], r["county_name"]) for r in csv.DictReader(f)}
    assert {(r["county_fips"], r["county_name"]) for r in rows()} == census


def test_build_regions_loads_table(con):
    build_regions(con)
    n, fips_type = con.execute("""
        SELECT count(*), any_value(typeof(county_fips)) FROM main.county_region
    """).fetchone()
    assert (n, fips_type) == (VA_COUNTY_EQUIVALENTS, "VARCHAR")
