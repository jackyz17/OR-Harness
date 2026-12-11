"""Persistent visibility boundary for frozen-memory experiments.

Activation is a one-time maintenance operation on an idle memory replica.
Membership lives in the same SQLite backup as the facts and has no timestamp
or rowid dependency. Only experience readers use this population.
"""
from __future__ import annotations

from contextlib import closing
import json
import sqlite3

from or_harness.core.storage import StorageError, resolve_home


STATE_KEY = "frozen_memory|boundary"
VERSION = "or-frozen-memory/1"
GUARD_PREFIX = "frozen_memory_guard_"


def _state(conn):
    row = conn.execute("SELECT value FROM meta WHERE key=?", (STATE_KEY,)).fetchone()
    if row is None:
        return None
    value = json.loads(row[0])
    if (value.get("version") != VERSION or type(value.get("execution_count")) is not int
            or value["execution_count"] < 0):
        raise StorageError("unrecognized frozen memory boundary")
    return value


def status(home):
    """Inspect the boundary without creating or opening a writable Store."""
    db = resolve_home(home) / "or_harness.db"
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
        return _state(conn)


def activate(store):
    """Freeze the current memory population. Repeated activation is read-only."""
    with store.transaction() as conn:
        existing = _state(conn)
        if existing is not None:
            return existing
        if conn.execute("SELECT 1 FROM pending_executions LIMIT 1").fetchone():
            raise StorageError("cannot freeze memory while execution facts are staged")

        conn.execute("CREATE TABLE frozen_memory_executions (execution_id TEXT PRIMARY KEY) WITHOUT ROWID")
        conn.execute("INSERT INTO frozen_memory_executions SELECT execution_id FROM executions")
        state = {"version": VERSION, "execution_count": conn.execute(
            "SELECT COUNT(*) FROM frozen_memory_executions").fetchone()[0]}

        def guard(table, operation, when=""):
            name = f"{GUARD_PREFIX}{table}_{operation.lower()}"
            conn.execute(f"CREATE TRIGGER {name} BEFORE {operation} ON {table} "
                         f"{when} BEGIN SELECT RAISE(ABORT, 'long-term memory is frozen'); END")

        for operation in ("INSERT", "UPDATE", "DELETE"):
            for table in ("frozen_memory_executions", "strategic_entries", "cold_archive",
                          "rule_versions", "rule_checks", "rule_events"):
                guard(table, operation)
            ref = "NEW" if operation == "INSERT" else "OLD"
            condition = f"{ref}.key='{STATE_KEY}'"
            if operation == "UPDATE":
                condition += f" OR NEW.key='{STATE_KEY}'"
            if operation == "INSERT":
                condition += f" AND EXISTS (SELECT 1 FROM meta WHERE key='{STATE_KEY}')"
            guard("meta", operation, f"WHEN {condition}")
        for operation in ("UPDATE", "DELETE"):
            guard("executions", operation, "WHEN EXISTS (SELECT 1 FROM frozen_memory_executions "
                  "WHERE execution_id=OLD.execution_id)")
            guard("condition_values", operation, "WHEN OLD.kind IN ('rule_body', 'rule_metadata')")
        guard("executions", "INSERT", "WHEN EXISTS (SELECT 1 FROM frozen_memory_executions "
              "WHERE execution_id=NEW.execution_id)")
        conn.execute("INSERT INTO meta (key,value) VALUES (?,?)", (STATE_KEY, store.dumps(state)))
        return state
