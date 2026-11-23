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

from src.build.clean.db import CLEAN, add_column, load_spatial, record_note
from src.config import VA_STATE_FIPS

VA_LAMBERT = "EPSG:3968"
TOP_PAIRS = 10

# The unit is the first of these whole words (or "#") plus the token after it, found anywhere
# before the city and "VA zip" segments, so "Lot 43" and "Lot 44" stay apart even when RentCast
# splits the street mid-name ("7350 Route, 29 Unit T2"). Whole words only, and the city is never
# searched: Sterling and Floyd start with "Ste" and "Fl" but aren't units.
UNIT_PATTERN = r"(?i)(\b(unit|apt|lot|ste|suite|bldg|fl)\b|#)\s*[^,\s]+"
# Duplicates should sit at the same spot; members farther than this from the kept record are
# counted in the build notes as possible false matches.
DUPLICATE_FAR_M = 50
# Fixed plausibility bounds (not data-derived): values outside are almost certainly data errors.
SQFT_MIN, SQFT_MAX = 200, 15_000
# More than 10 bedrooms is rare but real in big houses; it's impossible only when the floor area can't
# hold them. Building codes set 70 sqft as the smallest habitable room (IRC R304.1), and a home also
# needs a kitchen, bathrooms and halls, so under 100 sqft per bedroom can't be right. Among in-scope
# 11+ bedroom records nothing falls between 80 and 183 sqft per bedroom: below the gap are values like
# 482 bedrooms in 482 sqft (the square footage copied into bedrooms); above it, large houses.
BEDROOMS_MAX = 10
MIN_SQFT_PER_BEDROOM = 100
# 2026 is the year of the pull, so later years haven't happened; Jamestown (1607) was the first
# permanent English settlement in Virginia, so no house predates it.
YEAR_BUILT_MIN, YEAR_BUILT_MAX = 1607, 2026
# Attributes counted when choosing which duplicate record to keep.
COMPLETENESS_COLUMNS = ["bedrooms", "bathrooms", "square_footage", "lot_size", "year_built", "property_type"]


def load_county_shapes(con: duckdb.DuckDBPyConnection, zip_path: Path) -> None:
    load_spatial(con)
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


def add_duplicate_records(con: duckdb.DuckDBPyConnection) -> None:
    """Flag every record that repeats another record's street line, unit and zip.

    RentCast sometimes stores one house under two ids that differ only in the city name
    ("South, Chesterfield" vs "South Chesterfield", "Ashburn" vs "Brambleton"). Each group keeps
    one record, ranked by: most non-null attributes, then has an assessment, then has a listing,
    then the smallest id (so ties resolve the same way on every run). The others are flagged and
    point to it through duplicate_of. Records with no address or zip can't be grouped: NULL.
    """
    load_spatial(con)
    completeness = " + ".join(f"({c} IS NOT NULL)::INT" for c in COMPLETENESS_COLUMNS)
    con.execute(f"""
        CREATE TEMP TABLE dup AS
        WITH segments AS (
            SELECT *, string_split(formatted_address, ',') AS seg
            FROM {CLEAN}.properties
            WHERE formatted_address IS NOT NULL AND zip_code IS NOT NULL
        ),
        parts AS (
            SELECT p.id, p.zip_code, p.latitude, p.longitude,
                   lower(trim(p.seg[1])) AS street_line,
                   -- Everything before the last two segments (city, "VA zip"); collapse spaces so "#A" = "# A".
                   lower(regexp_replace(
                       regexp_extract(array_to_string(list_slice(p.seg, 1, len(p.seg) - 2), ','), '{UNIT_PATTERN}'),
                       '\\s+', '', 'g')) AS unit,
                   {completeness} AS completeness,
                   ta.property_id IS NOT NULL AS has_assessment,
                   ls.id IS NOT NULL AS has_listing
            FROM segments AS p
            LEFT JOIN (SELECT DISTINCT property_id FROM main.tax_assessments WHERE assessed_value IS NOT NULL) AS ta
                   ON ta.property_id = p.id
            LEFT JOIN (SELECT DISTINCT id FROM main.listings_sale) AS ls ON ls.id = p.id
        )
        SELECT *,
               row_number() OVER w AS rank_in_group,
               first_value(id) OVER w AS kept_id,
               first_value(latitude) OVER w AS kept_lat,
               first_value(longitude) OVER w AS kept_lon
        FROM parts
        WINDOW w AS (PARTITION BY street_line, unit, zip_code
                     ORDER BY completeness DESC, has_assessment DESC, has_listing DESC, id)
    """)
    add_column(con, "properties", "street_line", "VARCHAR", "SELECT id, street_line AS value FROM dup", ["id"])
    add_column(con, "properties", "unit", "VARCHAR", "SELECT id, unit AS value FROM dup", ["id"])
    add_column(con, "properties", "flag_duplicate_record", "BOOLEAN",
               "SELECT id, rank_in_group > 1 AS value FROM dup", ["id"])
    add_column(con, "properties", "duplicate_of", "VARCHAR",
               "SELECT id, kept_id AS value FROM dup WHERE rank_in_group > 1", ["id"])

    far = con.execute(f"""
        SELECT count(DISTINCT kept_id) FROM dup
        WHERE rank_in_group > 1 AND ST_Distance_Sphere(ST_Point(kept_lon, kept_lat), ST_Point(longitude, latitude)) > {DUPLICATE_FAR_M}
    """).fetchone()[0]
    record_note(con, "duplicate_far_apart", str(far))
    con.execute("DROP TABLE dup")


def add_plausibility_flags(con: duckdb.DuckDBPyConnection) -> None:
    """Fixed bounds on attributes; each flag is NULL when its input is NULL (nothing to judge)."""
    checks = {
        "flag_sqft_implausible": f"square_footage < {SQFT_MIN} OR square_footage > {SQFT_MAX}",
        "flag_bedrooms_implausible": f"""CASE WHEN bedrooms <= {BEDROOMS_MAX} THEN FALSE
                                            WHEN square_footage > 0 THEN square_footage / bedrooms < {MIN_SQFT_PER_BEDROOM} END""",
        "flag_year_built_implausible": f"year_built < {YEAR_BUILT_MIN} OR year_built > {YEAR_BUILT_MAX}",
    }
    for column, condition in checks.items():
        add_column(con, "properties", column, "BOOLEAN", f"SELECT id, ({condition}) AS value FROM {CLEAN}.properties", ["id"])
    add_column(con, "properties", "flag_zip_not_va", "BOOLEAN", f"""
        SELECT id, zip_code NOT IN (SELECT zcta FROM main.zips WHERE zcta IS NOT NULL) AS value
        FROM {CLEAN}.properties WHERE zip_code IS NOT NULL
    """, ["id"])
