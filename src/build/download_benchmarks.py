"""Download FHFA's county House Price Index and Zillow's rent index once, to check the Phase 6 growth figures.

The cached copies in data/reference/ pin the vintage the notebook was checked against; delete a file to
refresh it.

Run: uv run python -m src.build.download_benchmarks
"""

from pathlib import Path

from src.build.download_counties import _download
from src.config import FHFA_COUNTY_PATH, FHFA_COUNTY_URL, ZORI_COUNTY_PATH, ZORI_COUNTY_URL, ZORI_ZIP_PATH, ZORI_ZIP_URL


def download_benchmarks() -> list[Path]:
    return [_download(url, path) for url, path in ((FHFA_COUNTY_URL, FHFA_COUNTY_PATH), (ZORI_ZIP_URL, ZORI_ZIP_PATH),
                                                    (ZORI_COUNTY_URL, ZORI_COUNTY_PATH))]


def main() -> None:
    for path in download_benchmarks():
        print(f"{path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
