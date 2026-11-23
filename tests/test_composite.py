from datetime import date

from src.build.clean.composite import add_is_market_sale
from src.build.clean.db import add_column, copy_base, init_clean
from src.build.clean.sales_basic import SALE_KEYS
from tests.factories import insert

FLAGS = ["flag_a", "flag_b"]


def build(con, rows: dict[str, tuple]) -> None:
    """rows: property_id -> (flag_a, flag_b, flag_quick_resale)."""
    insert(con, "sales", [{"property_id": pid, "sale_date": date(2022, 6, 1), "sale_price": 300_000} for pid in rows])
    init_clean(con)
    copy_base(con, "sales")
    for i, column in enumerate(FLAGS + ["flag_quick_resale"]):
        values = " UNION ALL ".join(
            f"SELECT '{pid}' AS property_id, DATE '2022-06-01' AS sale_date, {_sql(v[i])}::BOOLEAN AS value"
            for pid, v in rows.items())
        add_column(con, "sales", column, "BOOLEAN", values, SALE_KEYS)


def _sql(v) -> str:
    return "NULL" if v is None else str(v).upper()


def market(con) -> dict[str, bool]:
    return dict(con.execute("SELECT property_id, is_market_sale FROM clean.sales").fetchall())


def test_all_pass_is_market(con):
    build(con, {"a": (False, False, False)})
    add_is_market_sale(con, FLAGS)
    assert market(con) == {"a": True}


def test_any_true_excludes(con):
    build(con, {"a": (True, False, False), "b": (False, True, False)})
    add_is_market_sale(con, FLAGS)
    assert market(con) == {"a": False, "b": False}


def test_null_counts_as_pass(con):
    # NULL means "couldn't judge", not "failed": it doesn't exclude the sale.
    build(con, {"a": (None, False, False), "b": (None, None, False)})
    add_is_market_sale(con, FLAGS)
    assert market(con) == {"a": True, "b": True}


def test_quick_resale_does_not_exclude(con):
    # Informational flags aren't passed in, so a quick resale is still a market sale.
    build(con, {"a": (False, False, True)})
    add_is_market_sale(con, FLAGS)
    assert market(con) == {"a": True}
