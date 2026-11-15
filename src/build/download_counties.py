"""Download the Census TIGER/Line county boundaries once (cached in data/reference/).

The clean build uses them to find each property's county from its coordinates, where
RentCast left the county empty.

Run: uv run python -m src.build.download_counties
"""

from pathlib import Path

import httpx

from src.config import REFERENCE_DIR, TIGER_COUNTY_PATH, TIGER_COUNTY_URL


def download_county_boundaries() -> Path:
    if TIGER_COUNTY_PATH.exists():
        return TIGER_COUNTY_PATH
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    # Write to a temp file so an interrupted download is never mistaken for a cached one.
    part_path = TIGER_COUNTY_PATH.with_suffix(".part")
    with httpx.stream("GET", TIGER_COUNTY_URL, timeout=120, follow_redirects=True) as resp:
        resp.raise_for_status()
        with part_path.open("wb") as f:
            for chunk in resp.iter_bytes():
                f.write(chunk)
    part_path.rename(TIGER_COUNTY_PATH)
    return TIGER_COUNTY_PATH


def main() -> None:
    path = download_county_boundaries()
    print(f"{path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
