"""Native controls on one home are independent of experimental composition."""
import os
import sqlite3
from unittest.mock import patch

from helpers import HarnessTestCase
from or_harness.api import ORHarness
from or_harness.core.schema import StrategicEntry
from or_harness.strategy.embedding_index import LAYER_EXECUTION, LocalHashEmbeddingBackend, document_digest
from or_harness.strategy.experience_scope import capture
from or_harness.strategy.strategic_bank import protect_knowledge
from or_harness.world_model import hplus
from or_harness.world_model.induction_gate import meta_write


class CountingEmbedding(LocalHashEmbeddingBackend):
    def __init__(self):
        super().__init__(dimension=32)
        self.batches = 0

    def embed_documents(self, texts):
        self.batches += 1
        return super().embed_documents(texts)


class TestMemoryAccess(HarnessTestCase):
    def harness(self, **kwargs):
        harness = ORHarness(self.home, embedding=kwargs.pop("embedding", CountingEmbedding()), **kwargs)
        self.addCleanup(harness.close)
        return harness

    def record(self, harness, task_id):
        record = self.make_record(execution_id=task_id, task_id=task_id)
        text = f"Allocate capacity for {task_id}."
        record.task_text_digest = document_digest(text)
        harness.store.put_task_text(task_id, text, record.task_text_digest)
        harness.bank.append(record)
        return record

    def entry(self, strategy):
        return StrategicEntry(entry_id="", strategy_id=strategy, pattern={"predicates": {"family": "routing"}})

    def test_experience_scope_bounds_stats_and_index_inventory_only(self):
        before = self.harness()
        original = self.record(before, "original")
        before.index_sync.rebuild(layer="execution")
        self.assertEqual(capture(before.store)["execution_count"], 1)
        before.close()

        harness = self.harness()
        new_fact = self.record(harness, "new")
        self.assertEqual(harness.bank.count(), 2)
        self.assertEqual(harness.bank.count(memory=True), 1)
        self.assertEqual(harness.bank.get("new").execution_id, new_fact.execution_id)
        self.assertIsNone(harness.bank.get("new", memory=True))
        self.assertEqual([r.execution_id for r in harness.bank.query(memory=True)], [original.execution_id])
        self.assertEqual(harness.index_sync.unindexed_counts()[LAYER_EXECUTION], 0)
        self.assertEqual(harness.index_sync.health()["layers"][LAYER_EXECUTION]["documents"], 1)
        self.assertEqual(harness.index_sync.sync_execution(new_fact)["state"], "skipped")
        self.assertFalse(harness.embedding_index.read_only)
        self.assertEqual(harness.index_sync.rebuild(layer="execution")["layers"][LAYER_EXECUTION]["items"], 1)
        self.assertTrue(harness.sbank.add(self.entry("new-rule")))
        self.assertEqual(hplus.mode(harness), "auto")

        with self.assertRaisesRegex(sqlite3.IntegrityError, "pinned for reuse"):
            harness.bank.delete_episode_executions([original.execution_id])
        result = harness.enforce_window(window_episodes=0, open_grace_days=0)
        self.assertEqual(result["removed_executions"], 1)
        self.assertEqual(harness.bank.get("original", memory=True).execution_id, original.execution_id)

    def test_knowledge_read_only_keeps_live_execution_reuse_and_indices(self):
        pre = self.harness()
        eid = pre.sbank.add(self.entry("old-rule"))
        protect_knowledge(pre.store)
        pre.close()
        harness = self.harness()
        harness.sbank.mark_consulted([eid], at=100)
        self.assertIsNone(harness.sbank.get(eid).last_consulted_at)
        with self.assertRaisesRegex(sqlite3.IntegrityError, "knowledge is read-only"):
            harness.sbank.add(self.entry("new-rule"))
        current = self.record(harness, "new")
        self.assertEqual(harness.bank.get("new", memory=True).execution_id, current.execution_id)
        self.assertEqual(harness.index_sync.sync_execution(current)["state"], "synced")
        self.assertEqual(hplus.mode(harness), "auto")

    def test_read_only_index_uses_vectors_without_embedding_on_update(self):
        before = self.harness()
        self.record(before, "old")
        before.index_sync.rebuild(layer="execution")
        original = before.embedding_index.path(LAYER_EXECUTION).read_bytes()
        before.close()

        embedding = CountingEmbedding()
        with patch.dict(os.environ, {"OR_EMBEDDING_INDEX_READ_ONLY": "1"}):
            harness = self.harness(embedding=embedding)
        new = self.record(harness, "new")
        self.assertEqual(harness.index_sync.sync_execution(new)["state"], "skipped")
        self.assertEqual(harness.embedding_index.remove(LAYER_EXECUTION, ["old"])["removed"], 0)
        self.assertEqual(len(harness.embedding_index.items(LAYER_EXECUTION)), 1)
        with self.assertRaisesRegex(ValueError, "embedding index is read-only"):
            harness.index_sync.rebuild(layer="execution")
        self.assertEqual(embedding.batches, 0)
        self.assertEqual(harness.embedding_index.path(LAYER_EXECUTION).read_bytes(), original)
        self.assertEqual(harness.bank.count(memory=True), 2)
        self.assertFalse(harness.sbank.read_only)

    def test_induction_pause_preserves_pending_work_independently(self):
        harness = self.harness(induction_mode="hplus")
        pending = {"induction_id": "previous", "task_id": "original", "episode_id": "ep",
                   "signal": {"decision": 1}, "selected": True, "mode": "hplus", "state": "pending"}
        with harness.store.transaction():
            meta_write(harness.store, hplus.JOB_PREFIX + "previous", pending)
        hplus.configure(harness, "frozen")
        self.assertEqual(hplus.get_job(harness, "previous"), pending)
        self.assertEqual(hplus.schedule_episode(harness, "new", "ep")["jobs"], [])
        with self.assertRaisesRegex(ValueError, "strategy library is frozen"):
            hplus.require_job(harness, "previous")
        self.assertFalse(harness.sbank.read_only)
        self.assertIsNone(harness.bank.reuse_scope)

    def test_execution_retention_and_calibration_archiving_are_separate(self):
        harness = self.harness()
        self.record(harness, "old")
        with patch.dict(os.environ, {"OR_EVIDENCE_RETENTION_ENABLED": "0",
                                     "OR_CALIBRATION_AUTO_ARCHIVE_ENABLED": "1"}):
            self.assertEqual(harness.enforce_window(window_episodes=0, open_grace_days=0)["n_evicted"], 0)
            from or_harness.world_model.episode_closeout import CalibrationPolicy
            self.assertTrue(CalibrationPolicy.from_env().auto_archive_enabled)
        with patch.dict(os.environ, {"OR_EVIDENCE_RETENTION_ENABLED": "1",
                                     "OR_CALIBRATION_AUTO_ARCHIVE_ENABLED": "0"}):
            self.assertEqual(harness.enforce_window(window_episodes=0, open_grace_days=0)["removed_executions"], 1)
            self.assertFalse(CalibrationPolicy.from_env().auto_archive_enabled)
