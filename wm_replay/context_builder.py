"""Feed explicitly admitted historical inputs to the framework's pure assembler."""
from pathlib import Path
import tempfile

from or_harness.api import ORHarness
from or_harness.world_model import conditional_history as ch, episode_closeout as ec
from or_harness.world_model.context import build_context, PredictionContext
from or_harness.world_model.contracts import CandidateRef
from or_harness.world_model.history_retrieval import build_history_retrieval, build_query_views
from or_harness.world_model.provider import NotConfiguredProvider
from or_harness.world_model.state import BeliefSnapshot
from or_harness.strategy.embedding_index import embed_queries
from .common import digest, read_json, write_json
from .dataset import validate
from .historical_view import materialize


def build(source, sample, backend, cache, config):
    # Material generation is sequential before any request workers start.
    # Freeze framework-produced timestamps to the proven historical boundary.
    from unittest.mock import patch
    retry = sample["execution_constraints"]["candidate_execution_policy"].get("max_execution_retries", 0)
    with patch("time.time", return_value=sample["cutoff"]), patch.dict("os.environ", {
        "OR_HARNESS_MAX_EXECUTION_RETRIES": str(retry), "OR_EMBEDDING_BACKEND":"none"
    }):
        return _build(source, sample, backend, cache, config)


def _build(source, sample, backend, cache, config):
    errors = validate(sample)
    if errors:
        raise ValueError("excluded replay sample: " + ", ".join(errors))
    if sample["asset_id"] != source.identity:
        raise ValueError("dataset source snapshot changed")
    import os
    material = {k: v for k, v in os.environ.items() if k.startswith(("OR_HARNESS_", "OR_CALIBRATION_"))}
    key = digest([sample["sample_id"], sample["cutoff"], source.identity, config["framework"]["source_digest"],
                  sample["snapshot"], sample["execution_constraints"], material, config.get("embedding"),
                  config["framework"]["component_source_digest"],
                  config.get("visibility", "conservative-v1")])
    path = Path(cache) / (key + ".json")
    if path.exists():
        raw = read_json(path)
        return PredictionContext.from_dict(raw["context"]), raw["visibility"]
    candidates = [CandidateRef.from_dict(item["candidate"]) for item in sample["candidates"]]
    snapshot = BeliefSnapshot.from_dict(sample["snapshot"])
    with tempfile.TemporaryDirectory(prefix="wm-replay-view-") as folder:
        harness = ORHarness(folder, embedding=backend, world_model=NotConfiguredProvider(), induction_mode="frozen")
        try:
            admitted, audit = materialize(source, harness, sample)
            window_n = ec.CalibrationPolicy.from_env().window
            episodes = sorted({(v["closeout"]["closed_at"], v["evaluation"]["task_id"], str(v["evaluation"].get("episode_id") or ""))
                               for v in admitted}, reverse=True)[:window_n] if window_n else []
            episode_keys = {(t, e) for _, t, e in episodes}
            recent = [v for v in admitted if (v["evaluation"]["task_id"], str(v["evaluation"].get("episode_id") or "")) in episode_keys]
            evaluations = [ec.StrategyPredictionEvaluation.from_dict(v["evaluation"]) for v in recent]
            window = [v["closeout"] for v in recent]
            derived = {"window": window, "evaluations": evaluations,
                       "by_id": {e.evaluation_id: (e, None) for e in evaluations}}
            summary = ec.build_calibration_summary(harness, derived=derived)
            pairs = ec.build_paired_feedback(harness, derived=derived)
            # Framework builders normally stamp a live publication time.
            # These are independent projections from proven pre-cutoff revisions.
            available = {v["evaluation"]["evaluation_id"]: v["available_at"] for v in admitted}
            publication = max(available.values(), default=0)
            pairs["published_at"] = summary["published_at"] = publication
            for fact in (pairs.get("observation_facts") or {}).get("rows") or []:
                fact["available_at"] = available[fact["evaluation_id"]]
            pairs.get("observation_facts", {})["available_at"] = publication
            from or_harness.world_model.execution_policy import policy_key
            policy = policy_key(sample["execution_constraints"]["candidate_execution_policy"])
            points = [v["point"] for v in admitted if policy_key(v["point"].get("execution_policy")) == policy]
            # Use the original predictor identity for identical A/B materials.
            original = sample["candidates"][0]["original_prediction"]
            from or_harness.world_model.contracts import StrategyOutcomePrediction
            model = ec._prediction_model_identity(StrategyOutcomePrediction.from_dict(original))
            harness.strategy_predictions.model_identity = original["trace"]["model_info"]
            conditional = ch.build_conditional_history(points, as_of=sample["cutoff"],
                source="replay_proven_historical_revisions", publication_time=publication,
                window={"kind": "cumulative_eligible_history", "limit": None}, prediction_model=model)
            conditional["temporal_scope"] = "cumulative_eligible_history"
            conditional["compatibility"] = {"execution_policy": sample["execution_constraints"]["candidate_execution_policy"]}
            profile = harness.profile(sample["task"])
            query_texts = [v["text"] for v in build_query_views(sample["task"], profile, candidates)]
            from or_harness.world_model.state import task_text
            query_texts.append(task_text(sample["task"]))
            vectors = embed_queries(backend, query_texts) if backend else None
            recall = harness.recall(sample["task"], profile=profile,
                                    query_vector=(vectors or {}).get(task_text(sample["task"])))
            history = build_history_retrieval(harness, task=sample["task"], profile=profile, candidates=candidates,
                episode_id=sample["episode_id"], cutoff=sample["cutoff"], paired_feedback=pairs,
                strategy_calibration=summary, execution_policy=sample["execution_constraints"]["candidate_execution_policy"],
                query_vectors=vectors)
            history["conditional_history"] = conditional
            selected = ec.paired_feedback_selection_from_block(pairs, task=sample["task"], profile=profile,
                recall_result=recall, candidates=candidates, scope=None)
            from or_harness.world_model.contracts import HarnessCapabilityEvidence
            capability = HarnessCapabilityEvidence(as_of=sample["cutoff"])
            context = build_context(task=sample["task"], profile=profile, snapshot=snapshot, recall_result=recall,
                capability=capability, execution_constraints=sample["execution_constraints"], paired_feedback=selected,
                strategy_calibration=summary, history_retrieval=history,
                context_id="replay-" + key[:24], created_at=sample["cutoff"])
            context.missing.extend([
                "Replay reconstructed from proven prior revisions; original retrieval pool unavailable.",
                "H+ review feedback omitted under the shared conservative visibility policy.",
            ])
            audit.update(cutoff=sample["cutoff"], cache_key=key, reference_model=model,
                         calibration_episodes=len(episode_keys), cumulative_points=len(points),
                         hplus_feedback="omitted_without_historical_receipt_versions")
            write_json(path, {"context": context.to_dict(), "visibility": audit})
            return context, audit
        finally:
            harness.close()
