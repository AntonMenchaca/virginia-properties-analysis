"""RentCast API client: cache-first, rate-limited, with retries.

Every response is saved under data/raw/rentcast/ before it's returned, and any
later request with the same endpoint and params is served from disk, so no call
is paid for twice. Every call that goes over the network is appended to
data/raw/rentcast/request_log.jsonl.

Usage:
    with RentCastClient(max_calls=30) as rc:
        markets = rc.get("markets", {"zipCode": "22201", "historyRange": 12})
        for page in rc.paginate("properties", {"state": "VA"}):
            records = page["data"]
"""

import hashlib
import json
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

import httpx

from src.config import RAW_DIR, require_env

BASE_URL = "https://api.rentcast.io/v1"
CACHE_DIR = RAW_DIR / "rentcast"
LOG_PATH = CACHE_DIR / "request_log.jsonl"

REQUESTS_PER_SECOND = 15  # RentCast's limit is 20
PAGE_SIZE = 500  # RentCast's max
MAX_RETRIES = 2
RETRY_STATUSES = {429, 500, 502, 503, 504}
# Pages of the same query share a cache id; only the offset differs.
PAGING_PARAMS = {"offset", "includeTotalCount"}


class BudgetExceeded(RuntimeError):
    """Raised instead of making a network call that would go over max_calls."""


class RentCastClient:
    def __init__(self, max_calls: int | None = None, timeout: float = 90, max_retries: int = MAX_RETRIES):
        # max_calls caps network calls (retries included) for this client; cache hits are free.
        self.max_calls = max_calls
        self.max_retries = max_retries
        self.calls_made = 0
        self._last_request = 0.0
        self._http = httpx.Client(
            base_url=BASE_URL,
            headers={"X-Api-Key": require_env("RENTCAST_API_KEY"), "Accept": "application/json"},
            # Statewide queries with includeTotalCount can be slow; a timeout still costs a call.
            timeout=timeout,
        )

    def __enter__(self) -> "RentCastClient":
        return self

    def __exit__(self, *exc) -> None:
        self._http.close()

    def get(self, endpoint: str, params: dict, refresh: bool = False) -> dict:
        """Return the response envelope for one request, from cache if possible.

        The envelope holds endpoint, params, status, total_count, and
        data (the parsed JSON body; None on a 404). refresh=True skips the cache
        and overwrites it.
        """
        params = {k: str(v) for k, v in sorted(params.items())}
        path = cache_path(endpoint, params)
        if path.exists() and not refresh:
            return json.loads(path.read_text())

        envelope = self._fetch(endpoint, params)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temp file so an interrupted run never leaves a half-written cache entry.
        part_path = path.with_suffix(".part")
        part_path.write_text(json.dumps(envelope, indent=2))
        part_path.rename(path)
        return envelope

    def paginate(self, endpoint: str, params: dict) -> Iterator[dict]:
        """Yield one envelope per page until the results run out.

        The first page asks for X-Total-Count, so its envelope's total_count is set.
        """
        offset = 0
        total = None
        while True:
            page_params = {**params, "limit": PAGE_SIZE, "offset": offset}
            if offset == 0:
                page_params["includeTotalCount"] = "true"
            envelope = self.get(endpoint, page_params)
            yield envelope

            if offset == 0:
                total = envelope["total_count"]
            offset += PAGE_SIZE
            records = envelope["data"] or []
            if len(records) < PAGE_SIZE or (total is not None and offset >= total):
                return

    def _fetch(self, endpoint: str, params: dict) -> dict:
        for attempt in range(self.max_retries + 1):
            if self.max_calls is not None and self.calls_made >= self.max_calls:
                raise BudgetExceeded(f"Reached max_calls={self.max_calls}")
            self._wait_for_slot()
            self.calls_made += 1

            try:
                resp = self._http.get(f"/{endpoint}", params=params)
            except httpx.TransportError as err:
                resp = None
                self._log(endpoint, params, status=None, error=repr(err))
            else:
                self._log(endpoint, params, status=resp.status_code, error=None)

            if resp is not None and resp.status_code in (200, 404):
                return make_envelope(endpoint, params, resp)
            if resp is not None and resp.status_code not in RETRY_STATUSES:
                # 400/401/403 etc.: bad params or key. Retrying won't help.
                raise RuntimeError(f"RentCast {resp.status_code} for {endpoint} {params}: {resp.text[:500]}")
            if attempt < self.max_retries:
                time.sleep(retry_delay(resp, attempt))

        raise RuntimeError(f"RentCast {endpoint} {params} failed after {self.max_retries} retries")

    def _wait_for_slot(self) -> None:
        wait = self._last_request + 1 / REQUESTS_PER_SECOND - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    def _log(self, endpoint: str, params: dict, status: int | None, error: str | None) -> None:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        entry = {"ts": now_iso(), "endpoint": endpoint, "params": params, "status": status, "error": error}
        with LOG_PATH.open("a") as f:
            f.write(json.dumps(entry) + "\n")


def cache_path(endpoint: str, params: dict) -> Path:
    query = {k: v for k, v in params.items() if k not in PAGING_PARAMS}
    query_id = hashlib.sha1(json.dumps(query, sort_keys=True).encode()).hexdigest()[:12]
    # Group by zip for per-zip queries (/markets), by state for statewide pulls.
    area = params.get("zipCode") or params.get("state") or "_all"
    offset = params.get("offset", "0")
    return CACHE_DIR / endpoint.replace("/", "_") / area / f"{query_id}_offset_{offset}.json"


def make_envelope(endpoint: str, params: dict, resp: httpx.Response) -> dict:
    total = resp.headers.get("X-Total-Count")
    return {
        "endpoint": endpoint,
        "params": params,
        "status": resp.status_code,
        "total_count": int(total) if total is not None else None,
        "data": resp.json() if resp.status_code == 200 else None,
    }


def retry_delay(resp: httpx.Response | None, attempt: int) -> float:
    retry_after = resp.headers.get("Retry-After") if resp is not None else None
    if retry_after is not None and retry_after.isdigit():
        return float(retry_after)
    return 2.0**attempt  # 1, 2, 4, ... seconds


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
