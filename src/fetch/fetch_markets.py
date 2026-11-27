"""Pull RentCast /markets stats for every Virginia zip.

/markets requires a zipCode, so this loops over data/reference/va_zips.csv (built by
src.build.build_zip_list), skipping NC/TN ZCTAs with only a sliver of land in Virginia.
Responses are cached by the client, so a re-run only fetches zips not yet on disk.

Run: uv run python -m src.fetch.fetch_markets --limit 3   # try a few first
     uv run python -m src.fetch.fetch_markets             # all zips (~903 calls)
"""

import argparse
from collections import Counter

import pandas as pd

from src.config import REFERENCE_DIR
from src.rentcast import RentCastClient

# Rental history starts Apr 2020 and sale history Jan 2024; 84 months reaches back to late 2019.
HISTORY_RANGE = 84
# Skips the 4 NC/TN ZCTAs with under 5% of their land in Virginia.
MIN_VA_LAND_SHARE = 0.05
# One call per zip; the cap stops a bug from spending far more than that.
MAX_CALLS = 1000


def load_va_zips() -> list[str]:
    zips = pd.read_csv(REFERENCE_DIR / "va_zips.csv", dtype={"zcta": str})
    return zips.loc[zips["va_land_share"] >= MIN_VA_LAND_SHARE, "zcta"].tolist()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only fetch the first N zips")
    args = parser.parse_args(argv)

    zips = load_va_zips()[: args.limit]
    statuses = Counter()
    with RentCastClient(max_calls=MAX_CALLS) as rc:
        for i, zip_code in enumerate(zips, 1):
            env = rc.get("markets", {"zipCode": zip_code, "dataType": "All", "historyRange": HISTORY_RANGE})
            statuses[env["status"]] += 1
            if i % 50 == 0 or i == len(zips):
                print(f"{i}/{len(zips)} zips, {rc.calls_made} API calls this run")

    # 404 = RentCast has no market stats for that zip.
    print(f"Done. Status counts: {dict(statuses)}. API calls this run: {rc.calls_made}")


if __name__ == "__main__":
    main()
