"""Columns added to clean.properties.

County from coordinates: every property has coordinates, so its county is the Census county
boundary the point falls inside. RentCast's own county is used only when the point is in no
boundary. When both exist, RentCast's county disagrees about 1.5% of the time, and the
disagreements follow the mailing-address city, not the location: houses with a "Lynchburg"
address in Campbell County are labeled Lynchburg city, and houses in Richmond city are labeled
Richmond County, about 70 km away. Virginia's independent cities are separate jurisdictions from the
counties around them, so the point decides. flag_county_mismatch keeps every disagreement
visible, and the build notes record the evidence (distances, top city/county pairs).

The zip's primary county isn't used either: it disagrees with RentCast's county about 11% of the time.

Coordinates: TIGER is NAD83 (EPSG:4269) and RentCast is WGS84 (EPSG:4326). They differ by
under 2 m in Virginia, so points are compared as-is. Distances are measured in Virginia
Lambert (EPSG:3968), whose unit is meters.
"""

import json
from pathlib import Path

import duckdb

from src.build.clean.db import CLEAN, add_column, record_note
from src.config import VA_STATE_FIPS

VA_LAMBERT = "EPSG:3968"
TOP_PAIRS = 10


def load_county_shapes(con: duckdb.DuckDBPyConnection, zip_path: Path) -> None:
    con.install_extension("spatial")
    con.load_extension("spatial")
    shp = f"/vsizip/{zip_path}/{zip_path.stem}.shp"
    con.execute(f"""
        CREATE TABLE {CLEAN}.county_shapes AS
        SELECT GEOID AS geoid, NAMELSAD AS name, geom
        FROM ST_Read('{shp}') WHERE STATEFP = '{VA_STATE_FIPS}'
    """)


def add_county_from_coords(con: duckdb.DuckDBPyConnection) -> None:
    # Inner join: points in no polygon (or with no coordinates) get no row, so they stay NULL.
    # A point inside two polygons would be a duplicate key, and add_column fails loudly on it.
    add_column(con, "properties", "county_fips_from_coords", "VARCHAR", f"""
        SELECT p.id, s.geoid AS value
        FROM {CLEAN}.properties AS p
        JOIN {CLEAN}.county_shapes AS s ON ST_Contains(s.geom, ST_Point(p.longitude, p.latitude))
    """, ["id"])
    add_column(con, "properties", "county_fips_final", "VARCHAR",
               f"SELECT id, coalesce(county_fips_from_coords, county_fips) AS value FROM {CLEAN}.properties",
               ["id"])
    add_column(con, "properties", "county_fips_source", "VARCHAR", f"""
        SELECT id, CASE WHEN county_fips_from_coords IS NOT NULL THEN 'coords'
                        WHEN county_fips IS NOT NULL THEN 'rentcast' END AS value
        FROM {CLEAN}.properties
    """, ["id"])
    # NULL when either side is missing: there's nothing to compare.
    add_column(con, "properties", "flag_county_mismatch", "BOOLEAN", f"""
        SELECT id, county_fips <> county_fips_from_coords AS value
        FROM {CLEAN}.properties
        WHERE county_fips IS NOT NULL AND county_fips_from_coords IS NOT NULL
    """, ["id"])
    record_county_evidence(con)


def record_county_evidence(con: duckdb.DuckDBPyConnection) -> None:
    agreement, no_polygon = con.execute(f"""
        SELECT avg((NOT flag_county_mismatch)::INT),
               count(*) FILTER (WHERE latitude IS NOT NULL AND longitude IS NOT NULL
                                  AND county_fips_from_coords IS NULL)
        FROM {CLEAN}.properties
    """).fetchone()
    record_note(con, "county_coords_agreement", "" if agreement is None else f"{agreement:.6f}")
    record_note(con, "county_coords_no_polygon", str(no_polygon))

    # How far each mismatched point sits from the county RentCast named. Coordinate jitter would
    # put points just across a line; points deep inside another county mean the label is wrong.
    # Project the 133 polygons once, not once per mismatched point.
    con.execute(f"""
        CREATE TEMP TABLE county_shapes_m AS
        SELECT geoid, name, ST_Transform(geom, 'EPSG:4269', '{VA_LAMBERT}', always_xy := true) AS geom_m
        FROM {CLEAN}.county_shapes
    """)
    con.execute(f"""
        CREATE TEMP TABLE county_mismatch AS
        SELECT r.name AS rentcast, x.name AS coords,
               ST_Distance(ST_Transform(ST_Point(p.longitude, p.latitude), 'EPSG:4269', '{VA_LAMBERT}', always_xy := true),
                           r.geom_m) AS distance_m
        FROM {CLEAN}.properties AS p
        JOIN county_shapes_m AS r ON r.geoid = p.county_fips
        JOIN county_shapes_m AS x ON x.geoid = p.county_fips_from_coords
        WHERE p.flag_county_mismatch
    """)
    n, median_m, within_100m = con.execute(
        "SELECT count(*), median(distance_m), avg((distance_m < 100)::INT) FROM county_mismatch"
    ).fetchone()
    pairs = con.execute(f"""
        SELECT rentcast, coords, count(*) AS n, round(median(distance_m)) AS median_m
        FROM county_mismatch GROUP BY ALL ORDER BY n DESC, rentcast LIMIT {TOP_PAIRS}
    """).fetchall()
    con.execute("DROP TABLE county_mismatch")
    con.execute("DROP TABLE county_shapes_m")

    record_note(con, "county_mismatch_rows", str(n))
    record_note(con, "county_mismatch_median_m", "" if median_m is None else f"{median_m:.0f}")
    record_note(con, "county_mismatch_within_100m_share", "" if within_100m is None else f"{within_100m:.6f}")
    record_note(con, "county_mismatch_top_pairs", json.dumps(
        [{"rentcast": r, "coords": c, "n": k, "median_m": m} for r, c, k, m in pairs]
    ))
