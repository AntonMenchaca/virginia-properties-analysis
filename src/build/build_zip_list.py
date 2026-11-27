"""Build the list of Virginia ZCTAs and how they overlap Virginia counties.

Downloads the Census 2020 ZCTA-to-county relationship file once (cached in
data/reference/), keeps every ZCTA with land in a Virginia county, and writes:

- data/reference/va_zcta_county.csv: one row per ZCTA x VA county overlap
- data/reference/va_zips.csv: one row per ZCTA, with its primary county

Run: uv run python -m src.build.build_zip_list
"""

import httpx
import pandas as pd

from src.config import REFERENCE_DIR, VA_COUNTY_EQUIVALENTS, VA_STATE_FIPS

RELATIONSHIP_URL = (
    "https://www2.census.gov/geo/docs/maps-data/data/rel2020/zcta520/"
    "tab20_zcta520_county20_natl.txt"
)
RELATIONSHIP_PATH = REFERENCE_DIR / "tab20_zcta520_county20_natl.txt"


def download_relationship_file() -> None:
    if RELATIONSHIP_PATH.exists():
        return
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    # Write to a temp file so an interrupted download is never mistaken for a cached one.
    part_path = RELATIONSHIP_PATH.with_suffix(".part")
    with httpx.stream("GET", RELATIONSHIP_URL, timeout=60, follow_redirects=True) as resp:
        resp.raise_for_status()
        with part_path.open("wb") as f:
            for chunk in resp.iter_bytes():
                f.write(chunk)
    part_path.rename(RELATIONSHIP_PATH)


def load_va_overlaps() -> pd.DataFrame:
    rel = pd.read_csv(RELATIONSHIP_PATH, sep="|", dtype=str, encoding="utf-8-sig")
    # Rows without a ZCTA are county area (mostly water) that no ZCTA covers.
    rel = rel[rel["GEOID_ZCTA5_20"].notna()]
    rel = rel[rel["GEOID_COUNTY_20"].str.startswith(VA_STATE_FIPS)]

    overlaps = pd.DataFrame({
        "zcta": rel["GEOID_ZCTA5_20"],
        "county_fips": rel["GEOID_COUNTY_20"],
        "county_name": rel["NAMELSAD_COUNTY_20"],
        "land_area_part": rel["AREALAND_PART"].astype("int64"),
        "zcta_land_area": rel["AREALAND_ZCTA5_20"].astype("int64"),
    })
    # A ZCTA that only touches a VA county over water isn't really in that county.
    overlaps = overlaps[overlaps["land_area_part"] > 0].copy()
    overlaps["land_share"] = overlaps["land_area_part"] / overlaps["zcta_land_area"]
    return overlaps.sort_values(["zcta", "county_fips"]).reset_index(drop=True)


def summarize_zips(overlaps: pd.DataFrame) -> pd.DataFrame:
    by_zcta = overlaps.groupby("zcta")
    primary = (
        overlaps.loc[by_zcta["land_area_part"].idxmax(), ["zcta", "county_fips", "county_name"]]
        .rename(columns={"county_fips": "primary_county_fips", "county_name": "primary_county_name"})
        .set_index("zcta")
    )
    # va_land_share < 1 means the ZCTA crosses the state line (e.g. Bristol, NoVA/DC).
    return (
        primary
        .join(by_zcta["land_share"].sum().rename("va_land_share"))
        .join(by_zcta.size().rename("n_va_counties"))
        .reset_index()
        .sort_values("zcta")
    )


def main() -> None:
    download_relationship_file()
    overlaps = load_va_overlaps()
    zips = summarize_zips(overlaps)

    overlaps.to_csv(REFERENCE_DIR / "va_zcta_county.csv", index=False)
    zips.to_csv(REFERENCE_DIR / "va_zips.csv", index=False)

    n_counties = overlaps["county_fips"].nunique()
    print(f"{len(zips)} VA ZCTAs across {n_counties} county-equivalents")
    print(f"{(zips['va_land_share'] < 0.999).sum()} ZCTAs cross the state line")
    if n_counties != VA_COUNTY_EQUIVALENTS:
        print(f"WARNING: expected {VA_COUNTY_EQUIVALENTS} county-equivalents, got {n_counties}")


if __name__ == "__main__":
    main()
