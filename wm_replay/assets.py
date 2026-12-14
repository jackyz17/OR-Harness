"""Take an SQLite read-only snapshot. Framework readers use only the RAM copy."""
from collections import Counter
from pathlib import Path
import json
import shutil
import sqlite3
import tempfile

from or_harness.core.storage import Store
from or_harness.core.evidence_encoding import resolve_values
from .common import digest, file_hash


class Source:
    def __init__(self, home):
        self.home = Path(home).expanduser().resolve()
        path = self.home / "or_harness.db"
        wal = Path(str(path) + "-wal")
        self.asset_paths = [path,wal]
        self.protected = {str(p): file_hash(p) for p in [path, wal, *sorted((self.home / "index").glob("*"))]
                          if p.is_file()}
        self.conn = sqlite3.connect(":memory:")
        # Copy bytes opened read-only, including any WAL, before SQLite sees
        # them: SQLite may create/update a shared-memory file even in mode=ro.
        # Such files and locks belong exclusively to this disposable directory.
        with tempfile.TemporaryDirectory(prefix="wm-replay-source-") as folder:
            local = Path(folder) / path.name
            shutil.copyfile(path, local)
            if wal.is_file():
                shutil.copyfile(wal, Path(str(local) + "-wal"))
            self.verify()
            readonly = sqlite3.connect(local.as_uri() + "?mode=ro", uri=True)
            try:
                readonly.backup(self.conn)
            finally:
                readonly.close()
        self.conn.row_factory = sqlite3.Row
        self.tables = {r[0] for r in self.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.identity = digest({"logical_sql": "\n".join(self.conn.iterdump()),
                                "indexes": {str(Path(p).relative_to(self.home)): h
                                            for p, h in self.protected.items() if "/index/" in p}})
        self.predictions = {r["prediction_id"]: self.decode(r["payload"])
                            for r in self.table("contract_predictions")}
        self.contexts = {r["context_id"]: self.decode(r["payload"]) for r in self.table("prediction_contexts")}
        self.actions = [self.decode(r["payload"]) for r in self.table("action_records")]
        self.executions = {r["execution_id"]: dict(r) for r in self.table("executions")}
        self.points = {r["prediction_id"]: dict(r) for r in self.table("wm_observation_points")}
        self.evaluations = {}
        for r in self.table("meta"):
            if r["key"].startswith("strategy_evaluation|"):
                raw = self.decode(r["value"])
                self.evaluations[raw["evaluation_id"]] = raw
        if "evaluations" in self.tables:
            for r in self.table("evaluations"):
                raw = self.decode(r["payload"])
                self.evaluations[raw["evaluation_id"]] = raw
        self.closeouts = {(r["task_id"], r["episode_id"]): dict(r) for r in self.table("episode_closeouts")}

    dumps = staticmethod(Store.dumps)

    @staticmethod
    def loads(raw):
        return Store.loads(raw)

    def decode(self, raw):
        return resolve_values(self, self.loads(raw))

    def table(self, name):
        if name not in self.tables:
            return []
        return list(self.conn.execute(f'SELECT * FROM "{name}"'))

    def get_prediction_context(self, cid):
        return next((r["payload"] for r in self.table("prediction_contexts") if r["context_id"] == cid), None)

    def inventory(self):
        return {"asset_id": self.identity, "home": str(self.home),
                "tables": {t: self.conn.execute(f'SELECT count(*) FROM "{t}"').fetchone()[0]
                           for t in sorted(self.tables)},
                "context_runtime_states": dict(Counter((c.get("runtime_body") or {}).get("state", "legacy")
                                                       for c in self.contexts.values())),
                "protection": self.protected}

    def verify(self):
        changed = [p for p, h in self.protected.items() if not Path(p).is_file() or file_hash(p) != h]
        present={str(p) for p in [*self.asset_paths,*sorted((self.home/"index").glob("*"))] if p.is_file()}
        changed.extend(sorted(present-set(self.protected)))
        if changed:
            raise RuntimeError("source assets changed during replay: " + ", ".join(changed))

    def close(self):
        try:
            self.verify()
        finally:
            self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
