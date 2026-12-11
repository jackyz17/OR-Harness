"""Optional stable population for reusing retained execution evidence."""

from contextlib import closing
import json
import sqlite3

from or_harness.core.storage import StorageError, resolve_home


SCOPE_KEY = "experience_scope|active"
SCOPE_VERSION = "or-experience-scope/1"


def read_scope(conn):
    row = conn.execute("SELECT value FROM meta WHERE key=?", (SCOPE_KEY,)).fetchone()
    if row is None:
        return None
    scope = json.loads(row[0])
    if (not isinstance(scope, dict) or scope.get("version") != SCOPE_VERSION
            or type(scope.get("execution_count")) is not int or scope["execution_count"] < 0):
        raise StorageError("invalid experience scope")
    return scope


def status(home):
    db = resolve_home(home) / "or_harness.db"
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
        return read_scope(conn)


def capture(store):
    """Pin the current set of recorded facts for reuse on an idle home.

    This does not affect raw fact reads, future recording, strategy
    knowledge, index publication or induction.
    """
    with store.transaction() as conn:
        current = read_scope(conn)
        if current is not None:
            return current
        if conn.execute("SELECT 1 FROM pending_executions LIMIT 1").fetchone():
            raise StorageError("capture the experience scope after recording staged executions")
        conn.execute("CREATE TABLE experience_scope_members (execution_id TEXT PRIMARY KEY) WITHOUT ROWID")
        conn.execute("INSERT INTO experience_scope_members SELECT execution_id FROM executions")
        scope = {"version": SCOPE_VERSION, "execution_count": conn.execute(
            "SELECT COUNT(*) FROM experience_scope_members").fetchone()[0]}
        conn.execute("INSERT INTO meta (key,value) VALUES (?,?)", (SCOPE_KEY, store.dumps(scope)))
        for operation in ("INSERT", "UPDATE", "DELETE"):
            reference = "NEW" if operation == "INSERT" else "OLD"
            condition = (f"EXISTS (SELECT 1 FROM experience_scope_members "
                         f"WHERE execution_id={reference}.execution_id)")
            if operation == "UPDATE":
                condition += " OR EXISTS (SELECT 1 FROM experience_scope_members WHERE execution_id=NEW.execution_id)"
            conn.execute(f"CREATE TRIGGER experience_scope_guard_executions_{operation.lower()} "
                         f"BEFORE {operation} ON executions WHEN {condition} "
                         "BEGIN SELECT RAISE(ABORT, 'execution is pinned for reuse'); END")
            conn.execute(f"CREATE TRIGGER experience_scope_guard_members_{operation.lower()} "
                         f"BEFORE {operation} ON experience_scope_members "
                         "BEGIN SELECT RAISE(ABORT, 'experience scope is fixed'); END")
            condition = f"{reference}.key='{SCOPE_KEY}'"
            if operation == "UPDATE":
                condition += f" OR NEW.key='{SCOPE_KEY}'"
            conn.execute(f"CREATE TRIGGER experience_scope_guard_meta_{operation.lower()} "
                         f"BEFORE {operation} ON meta WHEN {condition} "
                         "BEGIN SELECT RAISE(ABORT, 'experience scope is fixed'); END")
        return scope
