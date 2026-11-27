"""Pull RentCast inactive listings statewide, in daysOld windows covering 2020-2024.

Same approach as fetch_properties: one statewide result set can't be paged deep, so
the query (state=VA, status=Inactive) is split into 7-day daysOld windows (days since
listed), newest first, and any window over MAX_WINDOW_RECORDS is split in half.

daysOld counts back from today, so the windows sit on a fixed day grid from config
(LISTINGS_DAYS_OLD_MIN..MAX) instead of exact calendar years; that keeps cached pages
valid if a run is resumed on a later day. --year picks the windows covering that year
as of today. Listings outside 2020-2024 are dropped by listedDate when building the DB.

A window that fails (e.g. times out) is reported and skipped; re-running retries it,
and pages already fetched come from the cache.

Run: uv run python -m src.fetch.fetch_listings sale --year 2024 --windows 2   # quick test
     uv run python -m src.fetch.fetch_listings sale --year 2024               # one year
     uv run python -m src.fetch.fetch_listings sale                           # 2020-2024
"""

import argparse
import time
from datetime import date, timedelta

from src.config import LISTINGS_DAYS_OLD_MAX, LISTINGS_DAYS_OLD_MIN, VA_STATE_ABBR
from src.fetch import scrub_pii
from src.rentcast import BudgetExceeded, RentCastClient

ENDPOINTS = {"sale": "listings/sale", "rental": "listings/rental/long-term"}
YEARS = range(2020, 2025)
WINDOW_DAYS = 7
MAX_WINDOW_RECORDS = 5000
MAX_CALLS = 2000
# Fail faster than the client default; a stuck window is reported and the run moves on.
TIMEOUT_SECONDS = 60
MAX_RETRIES = 1


def days_ago(d: date) -> int:
    return (date.today() - d).days


def windows(year: int | None = None) -> list[tuple[int, int]]:
    """The fixed daysOld grid, newest first; with year, only windows overlapping it today."""
    starts = range(LISTINGS_DAYS_OLD_MIN, LISTINGS_DAYS_OLD_MAX, WINDOW_DAYS)
    grid = [(lo, min(lo + WINDOW_DAYS, LISTINGS_DAYS_OLD_MAX)) for lo in starts]
    if year is None:
        return grid
    newest, oldest = days_ago(date(year, 12, 31)), days_ago(date(year, 1, 1))
    return [(lo, hi) for lo, hi in grid if lo <= oldest and hi >= newest]


def pull_window(rc: RentCastClient, endpoint: str, lo: int, hi: int, failed: list) -> int:
    """Fetch every page of inactive listings listed lo..hi days ago. Returns the record count."""
    started = time.monotonic()
    listed = f"{date.today() - timedelta(days=hi)}..{date.today() - timedelta(days=lo)}"
    params = {"state": VA_STATE_ABBR, "status": "Inactive", "daysOld": f"{lo}:{hi}"}
    pages = rc.paginate(endpoint, params)
    n_records = n_pages = 0
    try:
        first = next(pages)
        total = first["total_count"] or 0
        if total > MAX_WINDOW_RECORDS and hi - lo > 1:
            mid = (lo + hi) // 2
            return pull_window(rc, endpoint, lo, mid, failed) + pull_window(rc, endpoint, mid, hi, failed)

        n_records, n_pages = len(first["data"] or []), 1
        for page in pages:
            n_records += len(page["data"] or [])
            n_pages += 1
    except BudgetExceeded:
        raise
    except RuntimeError as err:
        failed.append((lo, hi))
        print(f"{lo:>4}:{hi:<4} days  (listed {listed})  FAILED after {n_pages} pages: {str(err)[:150]}")
        return n_records

    print(
        f"{lo:>4}:{hi:<4} days  (listed {listed})  {n_records:>6,} listings  {n_pages:>3} pages  "
        f"{time.monotonic() - started:5.1f}s  ({rc.calls_made} calls this run)"
    )
    return n_records


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=ENDPOINTS)
    parser.add_argument("--year", type=int, choices=YEARS, help="only pull windows covering this year")
    parser.add_argument("--windows", type=int, help="only pull the newest N of the selected windows")
    args = parser.parse_args(argv)

    endpoint = ENDPOINTS[args.kind]
    failed: list[tuple[int, int]] = []
    n_records = 0
    with RentCastClient(max_calls=MAX_CALLS, timeout=TIMEOUT_SECONDS, max_retries=MAX_RETRIES) as rc:
        for lo, hi in windows(args.year)[: args.windows]:
            n_records += pull_window(rc, endpoint, lo, hi, failed)

    print(f"Done. {n_records:,} listings (one-day overlaps included). API calls this run: {rc.calls_made}")
    if failed:
        print(f"{len(failed)} windows failed: {failed}. Re-run the same command to retry them.")
    scrub_pii.main()  # agent, office and builder details never stay on disk


if __name__ == "__main__":
    main()
