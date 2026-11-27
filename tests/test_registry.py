from dataclasses import replace

import pytest

from src.build.clean.db import add_column, copy_base, init_clean
from src.build.clean.registry import Rule, check_order, validate


def noop(con):
    pass


def make_rule(name="flag_a", **overrides) -> Rule:
    return replace(Rule(name=name, table="sales", kind="flag", reason="a reason", threshold="fixed: x",
                        phases=(5,), apply=noop), **overrides)


def clean_sales_with(con, column: str, sql_type: str, value_sql: str) -> None:
    init_clean(con)
    copy_base(con, "sales")
    add_column(con, "sales", column, sql_type,
               f"SELECT property_id, sale_date, {value_sql} AS value FROM main.sales", ["property_id", "sale_date"])


def test_check_order_rejects_late_dependency():
    rules = [make_rule("flag_b", depends_on=("flag_a",)), make_rule("flag_a")]
    with pytest.raises(ValueError, match="flag_b"):
        check_order(rules)


def test_check_order_rejects_unknown_dependency():
    with pytest.raises(ValueError, match="flag_missing"):
        check_order([make_rule("flag_a", depends_on=("flag_missing",))])


def test_check_order_accepts_earlier_dependency():
    check_order([make_rule("flag_a"), make_rule("flag_b", depends_on=("flag_a",))])


def test_validate_rejects_missing_column(con):
    init_clean(con)
    copy_base(con, "sales")
    with pytest.raises(ValueError, match="flag_a"):
        validate(con, [make_rule("flag_a")])


def test_validate_rejects_bad_phase(con):
    clean_sales_with(con, "flag_a", "BOOLEAN", "TRUE")
    with pytest.raises(ValueError, match="phases"):
        validate(con, [make_rule("flag_a", phases=(5, 9))])


def test_validate_rejects_empty_reason(con):
    clean_sales_with(con, "flag_a", "BOOLEAN", "TRUE")
    with pytest.raises(ValueError, match="reason"):
        validate(con, [make_rule("flag_a", reason="")])


def test_validate_rejects_non_boolean_flag(con):
    clean_sales_with(con, "flag_a", "VARCHAR", "'yes'")
    with pytest.raises(ValueError, match="BOOLEAN"):
        validate(con, [make_rule("flag_a")])


def test_validate_accepts_level_varchar(con):
    clean_sales_with(con, "period", "VARCHAR", "'2020_2024'")
    validate(con, [make_rule("period", kind="level")])
