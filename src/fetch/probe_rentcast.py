"""Small RentCast listings probe (6 new calls, capped at 10) before deciding on a listings pull.

For /listings/sale and /listings/rental/long-term, statewide (state=VA), fetches one
page each of:
- inactive listings, with the total count
- active listings, with the total count
- inactive listings in a recent daysOld window, with the total count, to see whether
  the windows a listings pull would use are fast
- a small sample of inactive listings filtered with daysOld to 2020 (no total count,
  which is what made this slow), checking the returned listedDate values

Calls time out after 30s with no retries: a slow query is itself the answer.
Results are saved to data/probe_results.json.

Run: uv run python -m src.fetch.probe_rentcast
"""

import json
import time
from collections import Counter
from datetime import date

from src.config import DATA_DIR, VA_STATE_ABBR
from src.fetch import scrub_pii
from src.rentcast import PAGE_SIZE, BudgetExceeded, RentCastClient

MAX_CALLS = 10
TIMEOUT_SECONDS = 30
RESULTS_PATH = DATA_DIR / "probe_results.json"
LISTING_ENDPOINTS = ["listings/sale", "listings/rental/long-term"]
RECENT_WINDOW = "1:15"  # the size of window a daysOld-windowed pull would use
YEAR_2020 = (date(2020, 1, 1), date(2020, 12, 31))
SAMPLE_SIZE = 100
SORT_CANDIDATES = ["id", "listedDate", "lastSeenDate", "removedDate", "createdDate"]


def first_page(params: dict) -> dict:
    return {**params, "limit": PAGE_SIZE, "offset": 0, "includeTotalCount": "true"}


def days_ago(d: date) -> int:
    return (date.today() - d).days


def to_date(value: str | None) -> date | None:
    return date.fromisoformat(value[:10]) if value else None


def date_range(records: list[dict], field: str) -> dict | None:
    values = sorted(r[field][:10] for r in records if r.get(field))
    if not values:
        return None
    return {"min": values[0], "max": values[-1], "non_null": len(values)}


def detect_sort(records: list[dict]) -> list[str]:
    found = []
    for field in SORT_CANDIDATES:
        values = [r.get(field) for r in records]
        if len(values) < 2 or None in values:
            continue
        if values == sorted(values):
            found.append(f"{field} asc")
        elif values == sorted(values, reverse=True):
            found.append(f"{field} desc")
    return found


def summarize_listings(records: list[dict]) -> dict:
    return {
        "n": len(records),
        "statuses": dict(Counter(r.get("status") for r in records)),
        "with_price": sum(1 for r in records if r.get("price")),
        "listed_date": date_range(records, "listedDate"),
        "removed_date": date_range(records, "removedDate"),
        "last_seen_date": date_range(records, "lastSeenDate"),
        "created_date": date_range(records, "createdDate"),
        "history_events_per_listing": dict(sorted(Counter(len(r.get("history") or {}) for r in records).items())),
        "sorted_by": detect_sort(records),
    }


def probe(rc: RentCastClient, endpoint: str, label: str, params: dict,
          window: tuple[date, date] | None = None) -> dict:
    """Fetch one page and summarize it. With window, count records actually listed inside it."""
    print(f"{endpoint:26} {label:22}", end=" ", flush=True)
    started = time.monotonic()
    try:
        envelope = rc.get(endpoint, params)
    except BudgetExceeded:
        raise
    except RuntimeError as err:
        seconds = time.monotonic() - started
        print(f"FAILED after {seconds:.0f}s")
        return {"error": str(err)[:300], "seconds": round(seconds, 1)}

    seconds = time.monotonic() - started
    records = envelope["data"] or []
    total = envelope["total_count"]
    print(f"{seconds:5.1f}s  total={total}  records={len(records)}")
    result = {
        "seconds": round(seconds, 1),
        "total": total,
        "pages_needed": -(-total // PAGE_SIZE) if total else None,
        **summarize_listings(records),
    }
    if window:
        start, end = window
        listed = [to_date(r.get("listedDate")) for r in records]
        result["listed_inside_window"] = sum(1 for d in listed if d and start <= d <= end)
    return result


def main() -> None:
    start, end = YEAR_2020
    days_old_2020 = f"{days_ago(end)}:{days_ago(start)}"
    inactive = {"state": VA_STATE_ABBR, "status": "Inactive"}
    active = {"state": VA_STATE_ABBR, "status": "Active"}

    results = {}
    with RentCastClient(max_calls=MAX_CALLS, timeout=TIMEOUT_SECONDS, max_retries=0) as rc:
        try:
            for endpoint in LISTING_ENDPOINTS:
                results[endpoint] = {
                    "inactive": probe(rc, endpoint, "inactive", first_page(inactive)),
                    "active": probe(rc, endpoint, "active", first_page(active)),
                    "inactive_recent_window": {
                        "daysOld": RECENT_WINDOW,
                        **probe(rc, endpoint, f"inactive daysOld {RECENT_WINDOW}",
                                first_page({**inactive, "daysOld": RECENT_WINDOW})),
                    },
                    "inactive_listed_2020_sample": {
                        "daysOld": days_old_2020,
                        **probe(rc, endpoint, "inactive 2020 sample",
                                {**inactive, "daysOld": days_old_2020, "limit": SAMPLE_SIZE}, window=YEAR_2020),
                    },
                }
        except BudgetExceeded as err:
            results["budget_exceeded"] = str(err)
        results["calls_made"] = rc.calls_made

    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"\n{rc.calls_made} API calls. Full results saved to {RESULTS_PATH}")
    scrub_pii.main()  # the probe caches /properties and listing pages too


if __name__ == "__main__":
    main()
