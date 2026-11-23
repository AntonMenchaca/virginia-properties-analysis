"""Pull RentCast /properties statewide for every Virginia property sold since late 2019.

One statewide result set (~724k properties) can't be paged to the end: in the probe,
offset 723,500 timed out at 90s three times. So this stays statewide (state=VA) but
splits the query into sale-date windows with saleDateRange (days since last sale),
which keeps every offset to a few thousand. Windows overlap by one day; the
duplicates are removed by id when building the DB.

Run: uv run python -m src.fetch.fetch_properties --windows 2   # try the newest 2 windows first
     uv run python -m src.fetch.fetch_properties               # everything (~1,650 calls)
"""

import argparse
import time

from src.config import PROPERTIES_MAX_DAYS_SINCE_SALE, VA_STATE_ABBR
from src.fetch import scrub_pii
from src.rentcast import PAGE_SIZE, RentCastClient

# Starting window size in days. A window holding more than MAX_WINDOW_RECORDS is split
# in half, so offsets stay far below where the probe saw timeouts.
WINDOW_DAYS = 14
MAX_WINDOW_RECORDS = 5000
# ~724k properties / 500 per page ≈ 1,450 pages, plus a partial last page per window
# and one first page for each window that gets split.
MAX_CALLS = 2500


def windows() -> list[tuple[int, int]]:
    # Newest first. If the date rolls over mid-run, the older windows fetched later
    # shift toward newer dates, so they overlap the previous window instead of leaving a gap.
    starts = range(1, PROPERTIES_MAX_DAYS_SINCE_SALE, WINDOW_DAYS)
    return [(lo, min(lo + WINDOW_DAYS, PROPERTIES_MAX_DAYS_SINCE_SALE)) for lo in starts]


def pull_window(rc: RentCastClient, lo: int, hi: int) -> int:
    """Fetch every page of properties last sold lo..hi days ago. Returns the record count."""
    started = time.monotonic()
    params = {"state": VA_STATE_ABBR, "saleDateRange": f"{lo}:{hi}"}
    pages = rc.paginate("properties", params)
    first = next(pages)
    total = first["total_count"] or 0

    if total > MAX_WINDOW_RECORDS and hi - lo > 1:
        mid = (lo + hi) // 2
        return pull_window(rc, lo, mid) + pull_window(rc, mid, hi)

    n_records = len(first["data"] or [])
    n_pages = 1
    for page in pages:
        n_records += len(page["data"] or [])
        n_pages += 1
    print(
        f"{lo:>4}:{hi:<4} days  {n_records:>6,} properties  {n_pages:>3} pages  "
        f"{time.monotonic() - started:5.1f}s  ({rc.calls_made} calls this run)"
    )
    return n_records


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", type=int, help="only pull the newest N windows")
    args = parser.parse_args(argv)

    n_records = 0
    with RentCastClient(max_calls=MAX_CALLS) as rc:
        for lo, hi in windows()[: args.windows]:
            n_records += pull_window(rc, lo, hi)

    print(f"Done. {n_records:,} records (one-day overlaps included). API calls this run: {rc.calls_made}")
    scrub_pii.main()  # owner names and mailing addresses never stay on disk


if __name__ == "__main__":
    main()
