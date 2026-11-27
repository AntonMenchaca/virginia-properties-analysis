"""Remove personal data and fields we don't keep from the cached RentCast responses.

Run after every RentCast pull (the fetch modules also call it when they finish), so raw data on disk
never keeps these fields. Each file is rewritten in place, in the client's format, so the cache-first
client still finds it and never asks RentCast again. Every other field stays as received.

Removed, and why:
- /properties owner.names, owner.mailingAddress: who owns the home and where they get mail. Personal
  data, and no step uses it. owner.type (Individual / Organization) stays.
- listings (sale, and long-term rental if pulled) listingAgent, listingOffice: agents' and brokerages'
  names, emails, phones and websites. Personal data (many brokerages are named after a person), and no
  step uses it.
- listings builder (name, development, phone) and mlsNumber: not needed by any step, so not kept.

Each run appends what it removed to data/raw/rentcast/pii_scrub_log.jsonl. A second run removes nothing.

Run: uv run python -m src.fetch.scrub_pii
"""

import json
from datetime import UTC, datetime
from pathlib import Path

from src.config import RAW_DIR

RENTCAST_DIR = RAW_DIR / "rentcast"
LOG_PATH = RENTCAST_DIR / "pii_scrub_log.jsonl"
LISTING_FIELDS = [("listingAgent",), ("listingOffice",), ("builder",), ("mlsNumber",)]
# endpoint cache folder -> key paths removed from every record in the response's `data` list
SCRUB_FIELDS: dict[str, list[tuple[str, ...]]] = {
    "properties": [("owner", "names"), ("owner", "mailingAddress")],
    "listings_sale": LISTING_FIELDS,
    "listings_rental_long-term": LISTING_FIELDS,  # fetch_listings rental; not pulled so far
}


def _remove(record: dict, path: tuple[str, ...]) -> bool:
    parent = record
    for key in path[:-1]:
        parent = parent.get(key)
        if not isinstance(parent, dict):
            return False
    if path[-1] not in parent:
        return False
    del parent[path[-1]]
    return True


def scrub_tree(root: Path = RENTCAST_DIR) -> dict:
    """Scrub every cached response under root; returns what was removed."""
    files_scanned = files_changed = 0
    removed: dict[str, dict[str, int]] = {}
    for endpoint, paths in SCRUB_FIELDS.items():
        counts = removed.setdefault(endpoint, {".".join(p): 0 for p in paths})
        for file in sorted((root / endpoint).rglob("*.json")):
            files_scanned += 1
            envelope = json.loads(file.read_text())
            changed = False
            for record in envelope.get("data") or []:
                for path in paths:
                    if _remove(record, path):
                        counts[".".join(path)] += 1
                        changed = True
            if changed:
                files_changed += 1
                # Same write as the client's cache: a temp file, then rename, so a crash can't leave half a file.
                part = file.with_suffix(".part")
                part.write_text(json.dumps(envelope, indent=2))
                part.rename(file)
    return {"files_scanned": files_scanned, "files_changed": files_changed, "records_scrubbed": removed}


def main() -> dict:
    result = scrub_tree()
    entry = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), **result}
    with LOG_PATH.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"scrub_pii: {result['files_changed']:,} of {result['files_scanned']:,} files changed")
    for endpoint, counts in result["records_scrubbed"].items():
        print(f"  {endpoint}: " + ", ".join(f"{k} {n:,}" for k, n in counts.items()))
    return result


if __name__ == "__main__":
    main()
