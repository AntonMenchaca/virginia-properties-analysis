import json

import pytest

from src.build.build_db import LISTINGS_SALE_SCHEMA, listing_row
from src.fetch.scrub_pii import scrub_tree


def envelope(data) -> dict:
    return {"endpoint": "x", "params": {}, "status": 200, "data": data}


def write(path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(envelope(data), indent=2))


def read(path) -> list[dict]:
    return json.loads(path.read_text())["data"]


def property_record() -> dict:
    return {"id": "p1", "formattedAddress": "1 Main St", "ownerOccupied": True,
            "owner": {"names": ["Jane Doe"], "type": "Individual",
                      "mailingAddress": {"formattedAddress": "PO Box 1", "zipCode": "22201"}}}


def listing_record() -> dict:
    return {"id": "l1", "price": 400_000, "mlsName": "BrightMLS", "mlsNumber": "VAFX123",
            "listingAgent": {"name": "A Agent", "email": "a@x.com", "phone": "555"},
            "listingOffice": {"name": "Doe Realty", "phone": "555"},
            "builder": {"name": "B Homes", "development": "Oaks", "phone": "555"}}


def test_scrubs_owner_names_and_mailing_address_only(tmp_path):
    write(tmp_path / "properties/VA/a.json", [property_record()])
    scrub_tree(tmp_path)
    assert read(tmp_path / "properties/VA/a.json") == [
        {"id": "p1", "formattedAddress": "1 Main St", "ownerOccupied": True, "owner": {"type": "Individual"}}]


@pytest.mark.parametrize("folder", ["listings_sale", "listings_rental_long-term"])
def test_scrubs_listing_agent_office_builder_and_mls_number(tmp_path, folder):
    write(tmp_path / f"{folder}/VA/a.json", [listing_record()])
    scrub_tree(tmp_path)
    assert read(tmp_path / f"{folder}/VA/a.json") == [{"id": "l1", "price": 400_000, "mlsName": "BrightMLS"}]


def test_manifest_counts_records_per_field(tmp_path):
    write(tmp_path / "properties/VA/a.json", [property_record(), {"id": "p2", "owner": {"type": "Organization"}}])
    write(tmp_path / "listings_sale/VA/a.json", [listing_record()])
    m = scrub_tree(tmp_path)
    assert (m["files_scanned"], m["files_changed"]) == (2, 2)
    assert m["records_scrubbed"]["properties"] == {"owner.names": 1, "owner.mailingAddress": 1}
    assert m["records_scrubbed"]["listings_sale"]["mlsNumber"] == 1


def test_second_run_changes_nothing(tmp_path):
    path = tmp_path / "listings_sale/VA/a.json"
    write(path, [listing_record()])
    scrub_tree(tmp_path)
    after_first = path.read_text()
    m = scrub_tree(tmp_path)
    assert m["files_changed"] == 0 and path.read_text() == after_first


def test_null_data_and_other_endpoints_left_alone(tmp_path):
    # A page with no results has data: null; /markets responses carry no personal data and aren't touched.
    write(tmp_path / "properties/VA/empty.json", None)
    write(tmp_path / "markets/22201/a.json", {"id": "22201", "mlsNumber": "not a listing"})
    before = (tmp_path / "markets/22201/a.json").read_text()
    m = scrub_tree(tmp_path)
    assert m["files_changed"] == 0
    assert (tmp_path / "markets/22201/a.json").read_text() == before


def test_listing_row_has_no_scrubbed_columns():
    row = listing_row(listing_record())
    assert list(row) == LISTINGS_SALE_SCHEMA.names
    assert not {"mls_number", "listing_office", "builder_name", "builder_development"} & set(row)
