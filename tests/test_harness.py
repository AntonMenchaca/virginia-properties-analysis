import json
from datetime import date

from src.helpers import clear_outputs
from tests.factories import insert


def test_fixture_has_empty_main_tables(con):
    for t in ["properties", "sales", "tax_assessments", "listings_sale", "market_monthly", "acs", "zips"]:
        assert con.execute(f"SELECT count(*) FROM main.{t}").fetchone()[0] == 0


def test_insert_fills_missing_columns(con):
    insert(con, "sales", [{"property_id": "p1", "sale_date": date(2021, 1, 1)}])
    assert con.execute("SELECT sale_price FROM sales").fetchone()[0] is None


def test_clear_outputs(tmp_path):
    nb = tmp_path / "x.ipynb"
    nb.write_text(json.dumps({"cells": [{"cell_type": "code", "source": ["1"], "outputs": [{"text": "1"}],
        "execution_count": 3, "metadata": {}}], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
    clear_outputs.main([str(nb)])
    cell = json.loads(nb.read_text())["cells"][0]
    assert cell["outputs"] == [] and cell["execution_count"] is None and cell["source"] == ["1"]
