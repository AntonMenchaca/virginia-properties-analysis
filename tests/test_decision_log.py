import json
from dataclasses import replace
from datetime import date

from src.build.clean.db import add_column, copy_base, init_clean, record_note, record_threshold
from src.build.clean.decision_log import write_decision_log
from src.build.clean.registry import PHASES, Rule, check_order
from src.build.clean.rules import RULES
from src.build.clean.sales_basic import SALE_KEYS
from tests.factories import insert


def noop(con):
    pass


def rule(name, kind="flag", **overrides) -> Rule:
    return replace(Rule(name=name, table="sales", kind=kind, reason=f"why {name}", threshold="fixed: x",
                        phases=(5,), apply=noop), **overrides)


def four_sales(con, columns: dict[str, tuple[str, list]]) -> None:
    """Four sales; columns: name -> (sql type, four values)."""
    insert(con, "sales", [{"property_id": p, "sale_date": date(2022, 6, 1), "sale_price": 1} for p in "abcd"])
    init_clean(con)
    copy_base(con, "sales")
    for name, (sql_type, values) in columns.items():
        union = " UNION ALL ".join(
            f"SELECT '{p}' AS property_id, DATE '2022-06-01' AS sale_date, "
            f"{'NULL' if v is None else repr(v) if isinstance(v, str) else str(v).upper()}::{sql_type} AS value"
            for p, v in zip("abcd", values))
        add_column(con, "sales", name, sql_type, union, SALE_KEYS)


def test_rules_order_is_valid():
    check_order(RULES)


def test_every_rule_has_reason_and_phases():
    for r in RULES:
        assert r.reason.strip() and r.threshold.strip(), r.name
        assert r.phases and set(r.phases) <= PHASES, r.name
    # A rule names its output column, so names are unique within a table.
    keys = [(r.table, r.name) for r in RULES]
    assert len(keys) == len(set(keys))


def test_market_sale_uses_only_exclusion_flags():
    exclusion = [r.name for r in RULES if r.table == "sales" and r.kind == "flag" and not r.informational]
    assert "flag_quick_resale" not in exclusion and "flag_multi_parcel" in exclusion
    market = next(r for r in RULES if r.name == "is_market_sale")
    assert set(market.depends_on) == set(exclusion)


def test_log_counts_match_table(con, tmp_path):
    four_sales(con, {"flag_x": ("BOOLEAN", [True, True, False, None])})
    write_decision_log(con, [rule("flag_x")], tmp_path / "log.md")
    row = con.execute("SELECT n_rows, n_true, n_false, n_null FROM clean.rules WHERE rule = 'flag_x'").fetchall()
    assert row == [(4, 2, 1, 1)]


def test_level_value_counts(con, tmp_path):
    four_sales(con, {"grade": ("VARCHAR", ["high", "high", "low", None])})
    write_decision_log(con, [rule("grade", kind="level")], tmp_path / "log.md")
    counts = json.loads(con.execute("SELECT value_counts FROM clean.rules WHERE rule = 'grade'").fetchall()[0][0])
    assert counts == {"high": 2, "low": 1, "NULL": 1}


def test_markdown_contains_every_rule(con, tmp_path):
    four_sales(con, {"flag_x": ("BOOLEAN", [True, False, False, False]),
                     "grade": ("VARCHAR", ["a", "b", "b", "b"])})
    rules = [rule("flag_x"), rule("grade", kind="level", reason="levels of something")]
    write_decision_log(con, rules, tmp_path / "log.md")
    text = (tmp_path / "log.md").read_text()
    for r in rules:
        assert f"`{r.name}`" in text and r.reason in text


def test_markdown_summarizes_thresholds_and_notes(con, tmp_path):
    four_sales(con, {"flag_x": ("BOOLEAN", [True, False, False, False])})
    record_threshold(con, "flag_x", "D", 293.1, n=19_000, method="density ratio")
    for key, lo, method in [("a|2022", -1.0, "own group"), ("b|2022", -3.0, "fallback to state"),
                            ("c|2022", None, "no fences: too few")]:
        record_threshold(con, "flag_y", "lo", lo, group_key=key, n=40, method=method)
    record_note(con, "flag_x_sensitivity", '{"1.5": 9, "3.0": 4}')
    write_decision_log(con, [rule("flag_x")], tmp_path / "log.md")
    text = (tmp_path / "log.md").read_text()
    assert "293.1" in text and "density ratio" in text
    # flag_y isn't a rule here: its grouped fences still appear, summarized.
    assert "flag_y" in text and "3 groups" in text and "1 fallback" in text and "1 without fences" in text
    assert "## Build notes" in text and "flag_x_sensitivity" in text and '{"1.5": 9, "3.0": 4}' in text


def test_rules_table_has_threshold_values(con, tmp_path):
    # clean.rules carries the stored values too, not only the cutoff text.
    four_sales(con, {"flag_x": ("BOOLEAN", [True, False, False, False])})
    record_threshold(con, "flag_x", "D", 293.1, n=19_000, method="density ratio")
    write_decision_log(con, [rule("flag_x")], tmp_path / "log.md")
    values = con.execute("SELECT threshold_values FROM clean.rules WHERE rule = 'flag_x'").fetchall()[0][0]
    assert "293.1" in values and "density ratio" in values
