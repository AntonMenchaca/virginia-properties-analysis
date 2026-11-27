"""The Rule definition, and checks that every rule is complete and runs in a valid order.

Each rule adds one column to a clean table. Its reason, threshold and phases are what the
decision log prints, so they're required, not optional documentation.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import duckdb

from src.build.clean.db import CLEAN

Kind = Literal["flag", "level", "composite"]
PHASES = {5, 6, 7, 8}  # 5 EDA, 6 price growth, 7 drivers, 8 price model


@dataclass(frozen=True)
class Rule:
    name: str  # output column name
    table: str  # clean table
    kind: Kind  # flag = BOOLEAN; level = categorical VARCHAR; composite = BOOLEAN from other flags
    reason: str
    threshold: str  # how the cutoff/levels were chosen; "fixed: ..." or "data-derived: ..."
    phases: tuple[int, ...]
    apply: Callable[[duckdb.DuckDBPyConnection], None]
    depends_on: tuple[str, ...] = ()
    informational: bool = False  # excluded from is_market_sale


def check_order(rules: list[Rule]) -> None:
    """Every dependency must be a known rule that runs earlier in the list."""
    names = {r.name for r in rules}
    seen: set[str] = set()
    for rule in rules:
        for dep in rule.depends_on:
            if dep not in names:
                raise ValueError(f"{rule.name} depends on unknown rule {dep}")
            if dep not in seen:
                raise ValueError(f"{rule.name} depends on {dep}, which runs after it")
        seen.add(rule.name)


def validate(con: duckdb.DuckDBPyConnection, rules: list[Rule]) -> None:
    """Each rule has its log fields filled in and produced a column of the right type."""
    for rule in rules:
        if not rule.reason.strip():
            raise ValueError(f"{rule.name}: empty reason")
        if not rule.threshold.strip():
            raise ValueError(f"{rule.name}: empty threshold")
        if not rule.phases or not set(rule.phases) <= PHASES:
            raise ValueError(f"{rule.name}: phases {rule.phases} must be a non-empty subset of {sorted(PHASES)}")

        found = con.execute(
            "SELECT data_type FROM information_schema.columns WHERE table_schema = ? AND table_name = ? AND column_name = ?",
            [CLEAN, rule.table, rule.name],
        ).fetchone()
        if found is None:
            raise ValueError(f"{rule.name}: no column {rule.name} in {CLEAN}.{rule.table}")
        if rule.kind in ("flag", "composite") and found[0] != "BOOLEAN":
            raise ValueError(f"{rule.name}: {rule.kind} column must be BOOLEAN, got {found[0]}")
