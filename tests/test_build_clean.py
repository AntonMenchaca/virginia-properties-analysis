from datetime import date, timedelta

import numpy as np
import pytest

from src.build import build_clean
from src.build.clean import properties
from src.build.clean.db import KEYS, load_spatial, table_checksums
from src.build.clean.rules import RULES
from tests.factories import insert
from tests.test_county_coords import SQUARES

SALE_DAY = date(2022, 6, 1)
M_PER_DEG_LAT = 111_195


def fake_shapes(con, zip_path) -> None:
    """Two made-up square counties instead of the TIGER download."""
    load_spatial(con)
    con.execute("CREATE TABLE clean.county_shapes (geoid VARCHAR, name VARCHAR, geom GEOMETRY)")
    for geoid, (name, wkt) in SQUARES.items():
        con.execute("INSERT INTO clean.county_shapes VALUES (?, ?, ST_GeomFromText(?))", [geoid, name, wkt])


def fixture_db(con) -> None:
    """A small database with every main table, shaped so every rule (and every derived cutoff) can run."""
    rng = np.random.default_rng(1)
    props, sales, tax, listings = [], [], [], []

    def add(pid, price, *, zip_code, lat, day=SALE_DAY, beds=3, listed=False):
        props.append({"id": pid, "formatted_address": f"{len(props)} Fake St, Town, VA {zip_code}",
                      "property_type": "Single Family", "county_fips": "51001", "zip_code": zip_code,
                      "latitude": lat, "longitude": -79.5, "bedrooms": beds, "square_footage": 1_800,
                      "year_built": 1990})
        sales.append({"property_id": pid, "sale_date": day, "sale_price": price})
        tax.extend([{"property_id": pid, "year": 2022, "assessed_value": int(price / 1.1), "land_value": 100_000,
                     "improvements_value": 200_000},
                    {"property_id": pid, "year": 2024, "assessed_value": int(price / 1.05), "land_value": 100_000,
                     "improvements_value": int(200_000 * float(np.exp(rng.normal(0.05, 0.03))))}])
        if listed:
            listings.append({"id": pid, "price": float(price) * float(np.exp(rng.normal(0, 0.02))),
                             "listed_date": day - timedelta(days=40), "bedrooms": beds, "year_built": 1990})

    # Bundled pairs ~20 m apart (D) and ungrouped same-zip, same-day pairs 1-10 km apart (the baseline).
    for i in range(60):
        base = 37.1 + 0.01 * (i % 10)
        add(f"b{i}a", 500_000 + i, zip_code=f"4{i:04d}", lat=base)
        add(f"b{i}b", 500_000 + i, zip_code=f"4{i:04d}", lat=base + 20 / M_PER_DEG_LAT)
        add(f"r{i}a", 300_000 + i, zip_code=f"5{i:04d}", lat=base, listed=True)
        add(f"r{i}b", 310_000 + i, zip_code=f"5{i:04d}", lat=base + float(rng.uniform(1_000, 10_000)) / M_PER_DEG_LAT,
            listed=True)
    # A 14-parcel portfolio deal among ordinary sales spread over the month (k).
    for i in range(14):
        add(f"lot-{i}", 6_000_000, zip_code="23860", lat=37.5 + 220 * i / M_PER_DEG_LAT)
    for i in range(40):
        add(f"o{i}", 250_000 + 1_000 * i, zip_code="23860", lat=37.5 + 50 * i / M_PER_DEG_LAT,
            day=SALE_DAY + timedelta(days=1 + i % 27))
    insert(con, "properties", props)
    insert(con, "sales", sales)
    insert(con, "tax_assessments", tax)
    insert(con, "listings_sale", listings)
    insert(con, "listings_sale_history", [{"property_id": "r0a", "event": "listed", "listed_date": SALE_DAY - timedelta(days=40),
                                           "price": 300_000.0}])
    insert(con, "zips", [{"zcta": z} for z in {p["zip_code"] for p in props}])
    # Rent cells: 20 zips x 12 months, half with 40 listings (the reference), half with 5.
    insert(con, "market_monthly", [
        {"zip_code": f"2{z:04d}", "kind": "rental", "month": date(2022, 1 + m, 1), "bedrooms": None,
         "average": float(1_500 * np.exp(rng.normal(0, 0.02 if z < 10 else 0.2))), "total_listings": 40 if z < 10 else 5}
        for z in range(20) for m in range(12)] + [
        {"zip_code": "20000", "kind": "sale", "month": date(2024, 1, 1), "bedrooms": None, "average": 4e5, "total_listings": 9}])
    insert(con, "acs", [{"vintage": 2024, "geo_level": "county", "geoid": "51001", "variable": f"v{i}",
                         "estimate": 1000.0, "moe": 100.0 * i, "estimate_note": None} for i in range(5)])


@pytest.fixture
def built(spatial_con, tmp_path, monkeypatch):
    monkeypatch.setattr(properties, "load_county_shapes", fake_shapes)
    fixture_db(spatial_con)
    before = table_checksums(spatial_con)
    build_clean.run(spatial_con, tmp_path / "counties.zip", tmp_path / "out")
    return spatial_con, tmp_path / "out", before


def test_main_tables_unchanged(built):
    con, _, before = built
    assert table_checksums(con) == before


def test_row_counts_preserved(built):
    con, _, _ = built
    for table in KEYS:
        main_n = con.execute(f"SELECT count(*) FROM main.{table}").fetchall()[0][0]
        clean_n = con.execute(f"SELECT count(*) FROM clean.{table}").fetchall()[0][0]
        assert clean_n == main_n, table


def test_every_rule_column_present(built):
    con, _, _ = built
    for rule in RULES:
        found = con.execute("SELECT count(*) FROM information_schema.columns WHERE table_schema = 'clean' "
                            "AND table_name = ? AND column_name = ?", [rule.table, rule.name]).fetchall()[0][0]
        assert found == 1, (rule.table, rule.name)


def test_build_is_idempotent(built, tmp_path):
    con, out, _ = built
    first = table_checksums(con, "clean")
    build_clean.run(con, tmp_path / "counties.zip", out)
    assert table_checksums(con, "clean") == first


def test_csvs_written(built):
    _, out, _ = built
    for table in [*KEYS, "rules", "rule_thresholds", "build_notes"]:
        assert (out / f"{table}.csv").exists(), table


def test_decision_log_written(built):
    _, out, _ = built
    text = (out / "decision_log.md").read_text()
    assert all(f"`{r.name}`" in text for r in RULES)


def test_changed_main_table_raises(spatial_con, tmp_path, monkeypatch):
    # If anything wrote to a main table, the build must say which one.
    monkeypatch.setattr(properties, "load_county_shapes", fake_shapes)
    fixture_db(spatial_con)
    original = build_clean.apply_rules

    def tampering(con):
        original(con)
        con.execute("DELETE FROM main.acs WHERE variable = 'v0'")

    monkeypatch.setattr(build_clean, "apply_rules", tampering)
    with pytest.raises(RuntimeError, match="acs"):
        build_clean.run(spatial_con, tmp_path / "counties.zip", tmp_path / "out")


def test_each_build_note_recorded_once(built):
    con, _, _ = built
    repeated = con.execute("SELECT topic FROM clean.build_notes GROUP BY 1 HAVING count(*) > 1").fetchall()
    assert repeated == []
