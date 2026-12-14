"""Conservative as-of projection into a disposable Harness home."""
from collections import Counter
import json

from or_harness.core.schema import StrategicEntry
from or_harness.strategy.embedding_index import document_digest
from or_harness.world_model.conditions import get_value
from or_harness.world_model.contracts import StrategyOutcomePrediction
from or_harness.world_model.episode_closeout import (
    StrategyPredictionEvaluation, _evaluation_execution_ids, _put_evaluation)
from .common import finite, read_json, write_json


def before(value, cutoff):
    return finite(value) and value < cutoff


def eligible_history(source, sample):
    """A current numeric revision needs its own pre-cutoff availability proof."""
    cutoff = sample["cutoff"]
    selected, rejected = [], Counter()
    for raw in source.evaluations.values():
        pid = raw.get("prediction_id")
        point = source.points.get(pid)
        close = source.closeouts.get((raw["task_id"], str(raw.get("episode_id") or "")))
        if raw["task_id"] == sample["task_id"]:
            rejected["target_task"] += 1
            continue
        if not point or not close or not close["published"]:
            rejected["publication_proof_missing"] += 1
            continue
        ids = json.loads(close["evaluation_ids"]) if isinstance(close["evaluation_ids"], str) else close["evaluation_ids"]
        if raw["evaluation_id"] not in ids or point["evaluation_id"] != raw["evaluation_id"]:
            rejected["evaluation_binding"] += 1
            continue
        if not all(before(t, cutoff) for t in (raw.get("created_at"), close["closed_at"], point["updated_at"])):
            rejected["future_or_ambiguous_revision"] += 1
            continue
        value = source.decode(point["payload"])
        if value.get("prediction_id") != pid or value.get("evaluation_id") != raw["evaluation_id"]:
            rejected["observation_point_binding"] += 1
            continue
        if not point["active"] or not before(value.get("available_at"), cutoff):
            rejected["inactive_or_unproven_availability"] += 1
            continue
        if not before((value.get("source_times") or {}).get("evaluation"), cutoff):
            rejected["unknown_revision_source_time"] += 1
            continue
        prediction = source.predictions.get(pid)
        if not prediction or prediction["candidate"].get("task_id") != raw["task_id"]:
            rejected["missing_or_mismatched_prediction"] += 1
            continue
        selected.append({"evaluation": raw, "prediction": prediction, "point": value,
                         "available_at": max(raw["created_at"], close["closed_at"], point["updated_at"], value["available_at"]),
                         "closeout": close})
    return selected, dict(rejected)


def _safe_record(source, raw, cutoff):
    from or_harness.core.evidence_encoding import expand_payload

    value = expand_payload(source.loads(raw["payload"]), source)
    # Final record bodies have no version log. Known later amendments make
    # their current contents unusable, even if the initial execution was old.
    identity = raw["execution_id"]
    for action in source.actions:
        related = action.get("linked_execution_id") == identity or (action.get("params") or {}).get("execution_id") == identity
        if related and not before(action.get("ended_at"), cutoff):
            return None
    if not before(value.get("created_at"), cutoff) or value.get("source") != "executed":
        return None
    return value


def copy_values(source, harness, roots):
    """Copy only the immutable value closure referenced by admitted evidence."""
    pending = list(roots)
    seen = set()
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, str) and item not in seen:
            seen.add(item)
            row = source.conn.execute("SELECT * FROM condition_values WHERE value_id=?", (item,)).fetchone()
            if row is not None:
                with harness.store.transaction() as conn:
                    conn.execute("INSERT OR IGNORE INTO condition_values VALUES(?,?,?)", tuple(row))
                pending.append(source.loads(row["payload"]))


def restore_rules(source, harness, sample):
    """Rebuild public versions from immutable bodies and pre-cutoff events."""
    cutoff = sample["cutoff"]
    by_entry, counts = {}, Counter()
    # Applicability revisions are monotonic but have no timestamps. A frozen
    # revision bounds them without inferring time from the final entry state.
    revision = (sample["snapshot"].get("coverage") or {}).get("availability_revision")
    availability = {}
    if isinstance(revision, int):
        for row in sorted(source.table("knowledge_availability"), key=lambda r:r["revision"]):
            if row["revision"] <= revision:
                availability[row["entry_id"]] = source.loads(row["payload"])
    for version in source.table("rule_versions"):
        if before(version["created_at"], cutoff):
            by_entry.setdefault(version["entry_id"], []).append(dict(version))
    for entry_id, versions in by_entry.items():
        if not availability.get(entry_id, {}).get("present"):
            counts["historical_availability_unproven_or_absent"] += 1
            continue
        events = [source.decode(row["payload"]) for row in source.table("rule_events")
                  if row["entry_id"] == entry_id and before(row["created_at"], cutoff)]
        events.sort(key=lambda event: (event["at"], event["event_id"]))
        publications = [e for e in events if e.get("kind") == "publication"]
        if not publications or publications[-1].get("to") != "active":
            counts["unproven_publication_or_inactive"] += 1
            continue
        chosen = next((v for v in versions if v["version"] == publications[-1]["version"]), None)
        if not chosen:
            continue
        copy_values(source, harness, [chosen["body_ref"], chosen["metadata_ref"]])
        body = get_value(source, chosen["body_ref"])
        metadata = get_value(source, chosen["metadata_ref"])
        seed_ids = [item.get("execution_id") for item in metadata.get("seed_evidence") or []]
        if any(eid not in harness.bank_ids for eid in seed_ids if eid):
            counts["seed_evidence_unavailable_at_cutoff"] += 1
            continue
        # Final lifecycle/use statistics are deliberately never copied.
        entry = StrategicEntry(entry_id=str(entry_id), strategy_id=body.get("strategy_id") or "rule-" + str(entry_id),
                               pattern={"predicates": body.get("predicates") or {}}, status="validated",
                               rule={"state": "active", "active_version": chosen["version"],
                                     "candidate_version": None})
        with harness.store.transaction() as conn:
            conn.execute("INSERT INTO strategic_entries(entry_id,strategy_id,scope_level,status,payload) VALUES(?,?,?,?,?)",
                         (str(entry_id), entry.strategy_id, "cell", entry.status, harness.store.dumps(entry.to_dict())))
            conn.execute("INSERT INTO rule_versions VALUES(?,?,?,?,?,?)", (
                str(entry_id), chosen["version"], chosen["body_ref"], chosen["metadata_ref"], chosen["created_at"], "active"))
            for row in source.table("rule_events"):
                if row["entry_id"] == entry_id and row["version"] == chosen["version"] and before(row["created_at"], cutoff):
                    conn.execute("INSERT INTO rule_events VALUES(?,?,?,?,?,?,?)", tuple(row))
            for row in source.table("rule_checks"):
                if row["entry_id"] == entry_id and row["version"] == chosen["version"] and before(row["created_at"], cutoff):
                    copy_values(source, harness, [source.loads(row["payload"])])
                    conn.execute("INSERT INTO rule_checks VALUES(?,?,?,?,?,?,?)", tuple(row))
        counts["restored"] += 1
    return dict(counts)


def materialize(source, harness, sample):
    history, rejected = eligible_history(source, sample)
    ids, skipped = set(), Counter()
    for item in history:
        e = StrategyPredictionEvaluation.from_dict(item["evaluation"])
        p = StrategyOutcomePrediction.from_dict(item["prediction"])
        actual = set(_evaluation_execution_ids(e)) | set(
            (e.cost.get("observed_fact") or {}).get("execution_ids") or [])
        recovered = []
        for eid in actual:
            row = source.executions.get(eid)
            record = _safe_record(source, row, sample["cutoff"]) if row else None
            if record is None:
                skipped["execution_version_unproven"] += 1
                continue
            recovered.append(record)
        # Keep numeric observations independently of retained execution prose.
        for record in recovered:
            raw = source.executions[record["execution_id"]]
            copy_values(source, harness, [record])
            with harness.store.transaction() as conn:
                conn.execute("INSERT OR IGNORE INTO executions VALUES(?,?,?,?,?,?,?,?)", (
                    raw["execution_id"], raw["task_id"], raw["strategy_id"], raw["family"], raw["group_l1"],
                    raw["source"], raw["created_at"], harness.store.dumps(record)))
            ids.add(record["execution_id"])
        harness.strategy_predictions._save(p)
        _put_evaluation(harness.store, e)
        close = item["closeout"]
        harness.store.put_closeout_registry(close["task_id"], close["episode_id"], closed_at=close["closed_at"],
            terminal_state=close["terminal_state"], evaluation_ids=json.loads(close["evaluation_ids"]), published=True)
    harness.bank_ids = ids
    # Immutable values are dereferenced only from admitted records or rule versions.
    with harness.store.transaction() as conn:
        for row in source.table("task_texts"):
            if before(row["created_at"], sample["cutoff"]) and row["task_id"] != sample["task_id"]:
                conn.execute("INSERT OR IGNORE INTO task_texts VALUES(?,?,?,?)", tuple(row))
    rule_counts = restore_rules(source, harness, sample)
    indexes = {}
    from or_harness.strategy.embedding_index import LAYER_EXECUTION, LAYER_STRATEGIC
    for layer in (LAYER_EXECUTION, LAYER_STRATEGIC):
        path = source.home / "index" / (layer + ".embedding.json")
        if not path.exists():
            indexes[layer] = {"state": "missing", "included": 0}
            continue
        data = read_json(path)
        backend = harness.embedding_index.backend if harness.embedding_index else None
        if backend is None or data.get("model_id") != backend.model_id or data.get("dimension") != backend.dimension:
            indexes[layer] = {"state": "embedding_model_or_dimension_mismatch", "included": 0}
            continue
        kept = []
        for vector in data.get("items") or []:
            if layer == LAYER_EXECUTION:
                record = harness.bank.get(str(vector.get("id")))
                text = harness.index_sync.execution_document(record) if record else None
            else:
                entry = harness.sbank.get(str(vector.get("id")))
                text = harness.index_sync.entry_document(entry) if entry else None
            if text is not None and vector.get("doc_digest") == document_digest(text):
                kept.append(vector)
        original_count = len(data.get("items") or [])
        data["items"] = kept
        write_json(harness.home / "index" / path.name, data)
        indexes[layer] = {"state": "filtered_before_top_k", "included": len(kept),
                          "excluded": original_count - len(kept)}
    return history, {"executions": sorted(ids), "history_evaluations": [r["evaluation"]["evaluation_id"] for r in history],
                     "rejected": rejected, "execution_exclusions": dict(skipped), "knowledge": rule_counts, "indexes": indexes}
