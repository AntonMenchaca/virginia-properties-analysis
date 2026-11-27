import json
import zipfile

import pytest

from src.build.clean.db import copy_base, init_clean
from src.build.clean.properties import add_county_from_coords, load_county_shapes
from tests.factories import insert

# Two made-up 1x1 degree "counties", side by side.
SQUARES = {
    "51001": ("West County", "POLYGON((-80 37, -79 37, -79 38, -80 38, -80 37))"),
    "51003": ("East city", "POLYGON((-79 37, -78 37, -78 38, -79 38, -79 37))"),
}


def setup_shapes(con) -> None:
    init_clean(con)
    con.execute("CREATE TABLE clean.county_shapes (geoid VARCHAR, name VARCHAR, geom GEOMETRY)")
    for geoid, (name, wkt) in SQUARES.items():
        con.execute("INSERT INTO clean.county_shapes VALUES (?, ?, ST_GeomFromText(?))", [geoid, name, wkt])


def run(con, properties: list[dict]) -> dict[str, tuple]:
    insert(con, "properties", properties)
    setup_shapes(con)
    copy_base(con, "properties")
    add_county_from_coords(con)
    rows = con.execute(
        "SELECT id, county_fips_from_coords, county_fips_final, county_fips_source, flag_county_mismatch "
        "FROM clean.properties"
    ).fetchall()
    return {r[0]: r[1:] for r in rows}


def test_point_inside_gets_county(spatial_con):
    out = run(spatial_con, [{"id": "a", "latitude": 37.5, "longitude": -79.5}])
    assert out["a"][0] == "51001"


def test_point_outside_gets_null(spatial_con):
    out = run(spatial_con, [{"id": "a", "latitude": 40.0, "longitude": -79.5}])
    assert out["a"][0] is None


def test_null_coords_give_null_county(spatial_con):
    out = run(spatial_con, [{"id": "a", "latitude": None, "longitude": None}])
    assert out["a"] == (None, None, None, None)


def test_final_prefers_coords(spatial_con):
    # RentCast's county follows the mailing city; the point is what's actually inside a boundary.
    out = run(spatial_con, [{"id": "a", "county_fips": "51003", "latitude": 37.5, "longitude": -79.5}])
    assert out["a"][1:3] == ("51001", "coords")


def test_final_falls_back_to_rentcast(spatial_con):
    out = run(spatial_con, [{"id": "a", "county_fips": "51003", "latitude": 40.0, "longitude": -79.5}])
    assert out["a"][1:3] == ("51003", "rentcast")


def test_final_uses_coords_when_rentcast_missing(spatial_con):
    out = run(spatial_con, [{"id": "a", "county_fips": None, "latitude": 37.5, "longitude": -78.5}])
    assert out["a"][1:3] == ("51003", "coords")


def test_county_mismatch_flag(spatial_con):
    out = run(spatial_con, [
        {"id": "match", "county_fips": "51001", "latitude": 37.5, "longitude": -79.5},
        {"id": "mismatch", "county_fips": "51001", "latitude": 37.5, "longitude": -78.5},
        {"id": "no_rentcast", "county_fips": None, "latitude": 37.5, "longitude": -78.5},
        {"id": "no_polygon", "county_fips": "51001", "latitude": 40.0, "longitude": -79.5},
    ])
    assert {k: v[3] for k, v in out.items()} == {
        "match": False, "mismatch": True, "no_rentcast": None, "no_polygon": None,
    }


def test_mismatch_evidence_notes(spatial_con):
    run(spatial_con, [
        {"id": "match", "county_fips": "51001", "latitude": 37.5, "longitude": -79.5},
        {"id": "mismatch", "county_fips": "51001", "latitude": 37.5, "longitude": -78.5},
    ])
    notes = dict(spatial_con.execute("SELECT topic, value FROM clean.build_notes").fetchall())
    assert int(notes["county_mismatch_rows"]) == 1
    # The point sits 0.5 degrees of longitude east of West County's edge: about 44 km at 37.5N.
    assert 40_000 < float(notes["county_mismatch_median_m"]) < 48_000
    assert float(notes["county_mismatch_within_100m_share"]) == 0.0
    pairs = json.loads(notes["county_mismatch_top_pairs"])
    assert pairs == [{"rentcast": "West County", "coords": "East city", "n": 1,
                      "median_m": pairs[0]["median_m"]}]


def test_agreement_note_recorded(spatial_con):
    run(spatial_con, [
        {"id": "match", "county_fips": "51001", "latitude": 37.5, "longitude": -79.5},
        {"id": "mismatch", "county_fips": "51001", "latitude": 37.5, "longitude": -78.5},
        {"id": "no_rentcast", "county_fips": None, "latitude": 37.5, "longitude": -78.5},
    ])
    note = spatial_con.execute("SELECT value FROM clean.build_notes WHERE topic = 'county_coords_agreement'").fetchone()
    assert float(note[0]) == pytest.approx(0.5)


def test_no_polygon_note_recorded(spatial_con):
    run(spatial_con, [
        {"id": "inside", "latitude": 37.5, "longitude": -79.5},
        {"id": "outside", "latitude": 40.0, "longitude": -79.5},
        {"id": "no_coords", "latitude": None, "longitude": None},
    ])
    note = spatial_con.execute("SELECT value FROM clean.build_notes WHERE topic = 'county_coords_no_polygon'").fetchone()
    assert int(note[0]) == 1


def test_load_county_shapes_filters_to_virginia(spatial_con, tmp_path):
    # Write a tiny shapefile shaped like the TIGER file (STATEFP, GEOID), then zip it.
    shp_dir = tmp_path / "shp"
    shp_dir.mkdir()
    spatial_con.execute("""
        CREATE TABLE src AS
        SELECT * FROM (VALUES
            ('51', '51001', 'West County', ST_GeomFromText('POLYGON((-80 37, -79 37, -79 38, -80 38, -80 37))')),
            ('37', '37001', 'Other County', ST_GeomFromText('POLYGON((-80 35, -79 35, -79 36, -80 36, -80 35))'))
        ) AS v(STATEFP, GEOID, NAMELSAD, geom)
    """)
    spatial_con.execute(
        f"COPY src TO '{shp_dir / 'tl_2024_us_county.shp'}' (FORMAT GDAL, DRIVER 'ESRI Shapefile')"
    )
    zip_path = tmp_path / "tl_2024_us_county.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        for f in shp_dir.iterdir():
            z.write(f, f.name)

    init_clean(spatial_con)
    load_county_shapes(spatial_con, zip_path)
    assert spatial_con.execute("SELECT geoid, name FROM clean.county_shapes").fetchall() == [("51001", "West County")]
