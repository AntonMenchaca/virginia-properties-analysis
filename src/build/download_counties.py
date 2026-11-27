"""Download the Census county and ZCTA boundaries once (cached in data/reference/).

- TIGER/Line: the clean build uses them to find each property's county from its coordinates, where
  RentCast left the county empty.
- Cartographic boundary (500k): generalized and clipped to the coastline, for drawing maps: counties, and
  2020 ZCTAs for the zip-level maps.

Run: uv run python -m src.build.download_counties
"""

from pathlib import Path

import httpx

from src.config import (
    CB_COUNTY_PATH, CB_COUNTY_URL, CB_ZCTA_PATH, CB_ZCTA_URL, REFERENCE_DIR, TIGER_COUNTY_PATH, TIGER_COUNTY_URL,
)


def _download(url: str, path: Path) -> Path:
    if path.exists():
        return path
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    # Write to a temp file so an interrupted download is never mistaken for a cached one.
    part_path = path.with_suffix(".part")
    with httpx.stream("GET", url, timeout=120, follow_redirects=True) as resp:
        resp.raise_for_status()
        with part_path.open("wb") as f:
            for chunk in resp.iter_bytes():
                f.write(chunk)
    part_path.rename(path)
    return path


def download_county_boundaries() -> Path:
    return _download(TIGER_COUNTY_URL, TIGER_COUNTY_PATH)


def download_cartographic_counties() -> Path:
    return _download(CB_COUNTY_URL, CB_COUNTY_PATH)


def download_cartographic_zctas() -> Path:
    return _download(CB_ZCTA_URL, CB_ZCTA_PATH)


def main() -> None:
    for path in (download_county_boundaries(), download_cartographic_counties(), download_cartographic_zctas()):
        print(f"{path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
