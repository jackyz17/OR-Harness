"""Offline replay acceptance including future-information poison fixtures."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from wm_replay.assets import Source
from wm_replay.common import digest, framework_identity, read_json, write_json, write_rows
from wm_replay.dataset import extract, validate
from wm_replay.context_builder import build
from wm_replay.evaluator import metric, evaluate, compare
from wm_replay.fixed_request import vary, bundles
from wm_replay.runner import execute_one, prepare, run
from wm_replay.transport import parse

from g_fixtures import GCase
from or_harness.api import ORHarness
from or_harness.strategy.embedding_index import LocalHashEmbeddingBackend
from or_harness.world_model.contracts import CandidateRef, FAITHFUL_G_CONVENTION
from or_harness.world_model.strategy_prediction import (
    build_joint_strategy_outcome_request, build_strategy_outcome_request, system_prompt_for_request)
from or_harness.world_model.provider import HttpChatProvider
from or_harness.world_model import episode_closeout as ec
from test_build73_joint import content


class NativeFixture(GCase):
    def setUp(self):
        self.env=patch.dict(os.environ,{"OR_HARNESS_WM_PREDICTION_MODE":"independent",
            "OR_EMBEDDING_BACKEND":"none","OR_WM_ENABLE_THINKING":"0",
            "OR_WM_THINKING_TOKEN_BUDGET":"","OR_WM_RESPONSE_FORMAT":"json_object"})
        self.env.start()
        self.addCleanup(self.env.stop)
        super().setUp()
        self.cache=Path(self.home).parent/("replay-cache-"+Path(self.home).name)
        self.cache.mkdir()
        self.addCleanup(lambda: __import__("shutil").rmtree(self.cache))
        self.h.strategy_predictions.model_identity={"provider_model":"offline"}
        p=self.predict_g()
        r=self.run_g(p)
        self.check_g(r)
        self.close_g()
        self.history_execution=r.execution_id
        self.task={**self.task,"task_id":"target-first"}
        self.predict_g(episode="target-e")
        self.h.close()

    def sample(self,source):
        values=extract(source,tasks=["target-first"])
        self.assertEqual(len(values),1)
        self.assertEqual(validate(values[0]),[],values[0]["missing"])
        return values[0]

    def test_extract_and_reconstruct_private_view(self):
        with Source(self.home) as source:
            sample=self.sample(source)
            self.assertEqual(len(sample["candidates"]),1)
            self.assertEqual(sample["candidates"][0]["labels"]["values"],{})
            config={"framework":framework_identity(),"embedding":{"kind":"local-hashing","dimension":384}}
            ctx,audit=build(source,sample,LocalHashEmbeddingBackend(),self.cache,config)
            self.assertEqual(ctx.task_id,"target-first")
            self.assertIn(self.history_execution,audit["executions"])
            self.assertEqual(audit["calibration_episodes"],1)
            self.assertEqual(ctx.execution_constraints["candidate_execution_policy"],
                             sample["candidates"][0]["execution_policy"])
            self.assertNotIn(sample["candidates"][0]["prediction_id"],
                             json.dumps(ctx.history_retrieval))
            p=HttpChatProvider("http://unused","fixture","")
            request=build_strategy_outcome_request(ctx,CandidateRef.from_dict(sample["candidates"][0]["candidate"]),provider=p)
            self.assertTrue(request["request_size"]["sendable"])
            source.verify()

    def test_reconstructed_run_end_to_end_and_dataset_tampering_rejected(self):
        with Source(self.home) as source:
            sample=self.sample(source)
            protected=dict(source.protected)
        path=self.cache/"samples.jsonl"
        write_rows(path,[sample])
        config={"mode":"reconstructed","home":self.home,"dataset":str(path),
                "output":str(self.cache/"run"),"embedding":{"kind":"none"},
                "provider":{"base_url":"http://unused","model":"fixture"},
                "record_assets":True,"groups":[{"name":"a"},{"name":"b","thinking_token_budget":1024}]}
        calls=[]
        def call(body,config):
            request=json.loads(body["messages"][1]["content"])
            calls.append(body)
            return json.dumps(TestFixedAndMetrics().envelope(request)),.01
        result=run(config,call=call)
        self.assertEqual(result["completed"],2)
        self.assertEqual(calls[0]["messages"][1],calls[1]["messages"][1])
        self.assertEqual(set(read_json(self.cache/"run/evaluation.json")["groups"]),{"a","b"})
        self.assertEqual(run(config,call=call)["completed"],2)
        self.assertEqual(len(calls),2)
        with Source(self.home) as source:
            self.assertEqual(source.protected,protected)
        changed=copy.deepcopy(sample)
        changed["candidates"][0]["labels"]["values"]={"G":1}
        write_rows(path,[changed])
        with self.assertRaisesRegex(ValueError,"frozen records"):
            prepare(config)

    def test_cli_cannot_write_inventory_or_dataset_into_source_home(self):
        from wm_replay.cli import main
        for command in ("inventory","build-dataset"):
            with self.assertRaisesRegex(ValueError,"protected source"):
                main([command,"--home",self.home,"--output",str(Path(self.home)/"replay.json")])

    def test_future_records_rules_and_point_revisions_do_not_change_old_request(self):
        with Source(self.home) as source:
            sample=self.sample(source)
            config={"framework":framework_identity(),"embedding":{}}
            original,_=build(source,sample,None,self.cache/"a",config)
        h=ORHarness(self.home,embedding=LocalHashEmbeddingBackend(),world_model=self.provider)
        try:
            # These are real native logs from a later task, with a deliberately
            # conspicuous string that would expose future input contamination.
            self.h=h
            self.task={**self.task,"task_id":"FUTURE_LABEL_POISON"}
            p=self.predict_g(episode="future")
            r=self.run_g(p)
            self.check_g(r)
            self.close_g("future")
            with h.store.transaction() as c:
                # A rule and revised point at exactly cutoff must be excluded.
                c.execute("INSERT INTO rule_versions VALUES(?,?,?,?,?,?)",
                          ("999",1,"future-body","future-metadata",sample["cutoff"],"active"))
                event={"event_id":"future","entry_id":"999","version":1,"kind":"publication",
                       "at":sample["cutoff"],"to":"active"}
                c.execute("INSERT INTO rule_events VALUES(?,?,?,?,?,?,?)",
                          ("future","999",1,None,"publication",json.dumps(event),sample["cutoff"]))
        finally:
            h.close()
        with Source(self.home) as source:
            poisoned=copy.deepcopy(sample)
            poisoned["asset_id"]=source.identity
            modified,audit=build(source,poisoned,None,self.cache/"b",config)
            # Different asset hashes intentionally give different cache identities.
            for value in (original,modified):
                value.context_id="comparison"
            def differences(a,b,path=""):
                if isinstance(a,dict) and isinstance(b,dict):
                    return [p for k in a.keys() | b.keys() for p in differences(a.get(k),b.get(k),path+"."+k)]
                if isinstance(a,list) and isinstance(b,list) and len(a)==len(b):
                    return [p for i,(x,y) in enumerate(zip(a,b)) for p in differences(x,y,path+"."+str(i))]
                return [] if a==b else [path]
            delta=differences(original.provider_view(g_candidate=CandidateRef.from_dict(sample["candidates"][0]["candidate"])),
                             modified.provider_view(g_candidate=CandidateRef.from_dict(sample["candidates"][0]["candidate"])))
            self.assertEqual(delta,[])
            self.assertNotIn("FUTURE_LABEL_POISON",json.dumps(modified.to_dict()))
            self.assertNotIn(r.execution_id,audit["executions"])

    def test_invalid_binding_and_missing_snapshot_are_excluded(self):
        with Source(self.home) as source:
            sample=self.sample(source)
            p=source.predictions[sample["candidates"][0]["prediction_id"]]
            p["candidate"]["task_id"]="wrong-task"
            rejected=extract(source,tasks=["target-first"])[0]
            self.assertIn("candidate_task_episode_mismatch",rejected["missing"])
            source.conn.execute("DELETE FROM frozen_conditions")
            rejected=extract(source,tasks=["target-first"])[0]
            self.assertIn("solving_context_unrecoverable",rejected["missing"])

    def test_revision_at_cutoff_cannot_enter_history_statistics(self):
        from wm_replay.historical_view import eligible_history
        with Source(self.home) as source:
            sample=self.sample(source)
            history,_=eligible_history(source,sample)
            self.assertEqual(len(history),1)
            point=source.points[history[0]["prediction"]["prediction_id"]]
            point["updated_at"]=sample["cutoff"]
            history,reasons=eligible_history(source,sample)
            self.assertEqual(history,[])
            self.assertGreater(reasons["future_or_ambiguous_revision"],0)

    def test_source_is_read_only_and_survives_framework_construction(self):
        import sqlite3
        with Source(self.home) as source:
            sample=self.sample(source)
            before=dict(source.protected)
            uri=(Path(self.home)/"or_harness.db").as_uri()+"?mode=ro"
            with sqlite3.connect(uri,uri=True) as connection:
                with self.assertRaises(sqlite3.OperationalError):
                    connection.execute("DELETE FROM executions")
            build(source,sample,None,self.cache,{"framework":framework_identity(),"embedding":{}})
            source.verify()
            self.assertEqual(source.protected,before)

    def test_history_vectors_are_filtered_before_framework_top_k(self):
        from wm_replay.historical_view import materialize
        with Source(self.home) as source, tempfile.TemporaryDirectory() as folder:
            sample=self.sample(source)
            h=ORHarness(folder,embedding=LocalHashEmbeddingBackend(),induction_mode="frozen")
            try:
                _,audit=materialize(source,h,sample)
                vectors=h.embedding_index.items("execution_evidence")
                self.assertEqual({row["id"] for row in vectors},{self.history_execution})
                self.assertEqual(audit["indexes"]["execution_evidence"]["state"],"filtered_before_top_k")
                self.assertNotIn(sample["candidates"][0]["prediction_id"],json.dumps(vectors))
            finally:
                h.close()

    def test_historical_rule_uses_published_version_not_future_body(self):
        from wm_replay.historical_view import materialize
        from or_harness.world_model.conditions import put_value
        with Source(self.home) as source, tempfile.TemporaryDirectory() as folder:
            sample=self.sample(source)
            cutoff=sample["cutoff"]
            for version,at,text in ((1,cutoff-1,"EARLY_RULE"),(2,cutoff+1,"FUTURE_RULE_POISON")):
                body={"when":"assignment constraints","do":text,"expect":"preserve constraints","predicates":{}}
                body_ref=put_value(source.conn,source,"rule",body)
                metadata=put_value(source.conn,source,"rule_metadata",{"seed_evidence":[],"seed_fact_refs":{}})
                source.conn.execute("INSERT INTO rule_versions VALUES(?,?,?,?,?,?)",
                                    ("88",version,body_ref,metadata,at,"active"))
                event={"entry_id":"88","version":version,"event_id":"pub"+str(version),
                       "at":at,"to":"active","kind":"publication"}
                source.conn.execute("INSERT INTO rule_events VALUES(?,?,?,?,?,?,?)",
                                    (event["event_id"],"88",version,None,"publication",json.dumps(event),at))
            source.conn.execute("INSERT INTO knowledge_availability VALUES(?,?,?,?)",
                                (123,"88","availability",json.dumps({"present":True,"predicates":{}})))
            sample["snapshot"]["coverage"]["availability_revision"]=123
            h=ORHarness(folder,embedding=None,induction_mode="frozen")
            try:
                _,audit=materialize(source,h,sample)
                entry=h.sbank.get("88")
                self.assertEqual(entry.rule["active_version"],1)
                self.assertEqual(entry.rule["body"]["do"],"EARLY_RULE")
                self.assertNotIn("FUTURE_RULE_POISON",json.dumps(entry.to_dict()))
            finally:
                h.close()

    def test_multiple_candidates_preserve_order_and_unobserved_labels(self):
        from test_build73_joint import JointProvider
        h=ORHarness(self.home,world_model=JointProvider(),embedding=LocalHashEmbeddingBackend())
        task={**self.task,"task_id":"multi-first"}
        with patch.dict(os.environ,{"OR_HARNESS_WM_PREDICTION_MODE":"joint"}):
            result=h.plan_next(task,"E",candidates=[{"solver":solver,"method":{"name":solver,
                 "steps":["formulate assignment","check capacity"]}} for solver in ("highs","ortools","scip")])
        h.close()
        with Source(self.home) as source:
            samples=extract(source,tasks=["multi-first"])
            self.assertEqual(validate(samples[0]),[],samples[0]["missing"])
            self.assertEqual(len(samples[0]["candidates"]),3)
            self.assertEqual([i["candidate_id"] for i in samples[0]["candidates"]],
                             ["candidate_0","candidate_1","candidate_2"])
            self.assertTrue(all(not i["labels"]["values"] for i in samples[0]["candidates"]))

    def test_per_signal_truth_survives_partial_cost_and_binding_rejection(self):
        from wm_replay.dataset import label_record
        with Source(self.home) as source:
            raw=next(e for e in source.evaluations.values() if e["task_id"]!="target-first")
            pred=source.predictions[raw["prediction_id"]]
            close=source.closeouts[(raw["task_id"],raw["episode_id"])]
            labels=label_record(raw,pred,close)
            self.assertEqual(labels["values"]["G"],1)
            changed=copy.deepcopy(raw)
            changed["cost"]={}
            self.assertEqual(label_record(changed,pred,close)["values"]["G"],1)
            changed["prediction_id"]="wrong"
            self.assertEqual(label_record(changed,pred,close)["values"],{})


class TestFixedAndMetrics(unittest.TestCase):
    def body(self,n=2,fmt="json_schema"):
        with patch.dict(os.environ,{"OR_WM_RESPONSE_FORMAT":fmt,"OR_WM_ENABLE_THINKING":"1",
                                  "OR_WM_THINKING_TOKEN_BUDGET":"2048"}):
            provider=HttpChatProvider("http://unused","fixture","",max_output_tokens=12288)
        candidates=[CandidateRef(action_type="execute_strategy",task_id="t",strategy_id="s"+str(i),solver="python",
                                method={"name":str(i),"steps":["work"]}) for i in range(n)]
        from or_harness.world_model.context import PredictionContext, JointProblemRepresentation
        context=PredictionContext(context_id="fixed",task_id="t",task_digest="digest",snapshot_id="frozen-snapshot",
                                  joint=JointProblemRepresentation("t","Synthetic task"))
        request=(build_strategy_outcome_request(context,candidates[0],provider=provider) if n==1
                 else build_joint_strategy_outcome_request(context,candidates,provider=provider))
        body=provider.budget_payload(provider.prepare_request(
            {k:v for k,v in request.items() if k not in ("request_size","request_diagnostics")}),system_prompt_for_request(request))
        return body,json.loads(body["messages"][1]["content"])

    def envelope(self,request):
        if request.get("candidates"):
            if request.get("response_wire_format"):
                payload={"predictions":{c["candidate_id"]:{"candidate_digest":c["candidate_digest"],
                         **content(c["benefit_convention"])} for c in reversed(request["candidates"])}}
            else:
                payload={"predictions":[{"candidate_id":c["candidate_id"],"candidate_digest":c["candidate_digest"],
                         **content(c["benefit_convention"])} for c in reversed(request["candidates"])]}
        else:
            payload=content(request["benefit_convention"])
        return {"choices":[{"message":{"content":json.dumps(payload),"reasoning_content":"Recorded fixture reasoning"},
                           "finish_reason":"stop"}],"usage":{"prompt_tokens":80,"completion_tokens":40,
                           "completion_tokens_details":{"reasoning_tokens":15}}}

    def test_single_array_and_keyed_use_official_parser(self):
        for n,fmt in ((1,"json_object"),(2,"json_object"),(3,"json_schema")):
            with self.subTest(n=n,fmt=fmt):
                body,request=self.body(n,fmt)
                parsed=parse(self.envelope(request),request)
                self.assertEqual(len(parsed),n)
                self.assertTrue(all(p.status=="valid" for p in parsed))
                self.assertTrue(all(set(p.cost.measured)=={"remaining_latency_s","output_tokens","tool_calls","retries"} for p in parsed))
                if n>1:
                    bad=self.envelope(request)
                    payload=json.loads(bad["choices"][0]["message"]["content"])
                    if isinstance(payload["predictions"],dict):
                        del payload["predictions"][request["candidates"][0]["candidate_id"]]
                    else:
                        payload["predictions"][0]["candidate_digest"]="wrong"
                    bad["choices"][0]["message"]["content"]=json.dumps(payload)
                    with self.assertRaises(ValueError):
                        parse(bad,request)

    def test_fixed_variants_resume_and_cache_isolation(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            body,request=self.body()
            write_json(root/"capture.json",body)
            config={"mode":"fixed","captures":str(root/"capture.json"),"output":str(root/"out"),
                    "provider":{"model":"fixture","base_url":"http://unused"},
                    "groups":[{"name":"baseline"},{"name":"budget","thinking_token_budget":1024}]}
            calls=[]
            def call(body,config):
                calls.append(body)
                return json.dumps(self.envelope(request)),.03
            self.assertEqual(run(config,call=call)["completed"],2)
            self.assertEqual(len(calls),2)
            self.assertEqual(calls[0]["messages"][1],calls[1]["messages"][1])
            self.assertEqual(run(config,call=call)["completed"],2)
            self.assertEqual(len(calls),2)
            config["groups"][1]["thinking_token_budget"]=512
            run(config,call=call)
            self.assertEqual(len(calls),3)
            results=list((root/"out/results").rglob("result.json"))
            self.assertTrue(all(read_json(p)["reasoning"]=="Recorded fixture reasoning" for p in results))
            with self.assertRaises(ValueError):
                vary(body,{"enable_thinking":False,"thinking_token_budget":1024},root)

    def test_metrics_report_denominators_unknowns_and_paired_intersection(self):
        self.assertEqual(metric([(0,.1),(1,.9)],True)["auc"],1)
        self.assertIsNone(metric([(0,.1)],True)["auc"])
        self.assertEqual(metric([(10,8),(20,18)],False)["signed_bias"],-2)
        self.assertEqual(metric([(10,8),(20,18)],False)["spearman"]["value"],1)
        body,request=self.body(1)
        pred=parse(self.envelope(request),request)[0].to_dict()
        left=[{"sample_id":"s","state":"completed","candidates":[{"candidate_id":"candidate_0",
               "labels":{"G":1,"C.output_tokens":130},"prediction":pred}]}]
        right=copy.deepcopy(left)
        right[0]["candidates"][0]["prediction"]["benefit"]=None
        report=compare(left,right)
        self.assertNotIn("G",report["paired_intersection"])
        self.assertEqual(report["paired_intersection"]["C.output_tokens"]["n"],1)
        self.assertEqual(report["right"]["signals"]["G"]["prediction_coverage"],0)

    def test_over_budget_dry_run_and_output_inside_source_rejected(self):
        from wm_replay.runner import output_path
        with self.assertRaises(ValueError):
            output_path({"home":"/tmp/source","output":"/tmp/source/replay"})
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            body,_=self.body()
            write_json(root/"capture.json",body)
            config={"mode":"fixed","captures":str(root/"capture.json"),"output":str(root/"out"),
                    "material_env":{"OR_HARNESS_INPUT_BUDGET_TOKENS":"10"}}
            with self.assertRaises(ValueError):
                prepare(config)

    def test_provider_timeout_has_bounded_retries_and_saved_attempts(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            body,req=self.body(1)
            item={"run_key":"timeout","sample_id":"sample","group":"g","body":body,"request":req,
                  "control_hash":"h","request_hash":"r","user_hash":"u","labels":{"candidate_0":{"G":1}}}
            calls=[]
            def fail(*args):
                calls.append(1)
                raise TimeoutError("fixture timeout")
            result=execute_one(item,{"retries":1},root,call=fail)
            self.assertEqual(len(calls),2)
            self.assertEqual(result["state"],"failed")
            self.assertTrue(result["timeout"])
            self.assertEqual(len(list(root.rglob("attempt-*.json"))),2)

    def test_duplicate_identity_and_nonfinite_response_are_rejected(self):
        _,req=self.body(2,"json_object")
        envelope=self.envelope(req)
        payload=json.loads(envelope["choices"][0]["message"]["content"])
        payload["predictions"][1]=payload["predictions"][0]
        envelope["choices"][0]["message"]["content"]=json.dumps(payload)
        with self.assertRaises(ValueError):
            parse(envelope,req)
        envelope["choices"][0]["message"]["content"]='{"predictions": NaN}'
        with self.assertRaises(ValueError):
            parse(envelope,req)

    def test_missing_label_coverage_and_tied_auc_are_explicit(self):
        self.assertEqual(metric([(0,.5),(1,.5)],True)["auc"],.5)
        self.assertEqual(metric([],False)["n"],0)
        self.assertIsNone(metric([(1,1),(1,1)],False)["spearman"]["value"])
        self.assertEqual(evaluate([{"sample_id":"unknown","candidates":[{"candidate_id":"c0","labels":{}}]}])["unlabeled_candidates"],1)

    def test_query_embedding_cache_batches_and_keeps_dimensions_separate(self):
        from wm_replay.embedding import CachedQueries
        class Counting(LocalHashEmbeddingBackend):
            def __init__(self,dimension):
                super().__init__(dimension)
                self.n=0
            def embed_documents(self,texts):
                self.n+=1
                return super().embed_documents(texts)
        with tempfile.TemporaryDirectory() as folder:
            backend=Counting(32)
            cached=CachedQueries(backend,folder)
            values=cached.embed_documents(["task","method","task"])
            self.assertEqual(values[0],values[2])
            cached.embed_query("task")
            self.assertEqual(backend.n,1)
            other=Counting(64)
            CachedQueries(other,folder).embed_query("task")
            self.assertEqual(other.n,1)
            another=Counting(32)
            CachedQueries(another,folder,namespace={"endpoint":"other"}).embed_query("task")
            self.assertEqual(another.n,1)

    def test_group_metrics_are_not_pooled_and_multigroup_compare_rejected(self):
        records=[{"sample_id":"s","group":g,"candidates":[{"candidate_id":"candidate_0","labels":{"G":1}}]}
                 for g in ("a","b")]
        report=evaluate(records)
        self.assertEqual(report["groups"]["a"]["signals"]["G"]["labels_available"],1)
        self.assertEqual(report["groups"]["b"]["signals"]["G"]["labels_available"],1)
        with self.assertRaisesRegex(ValueError,"one experiment group"):
            compare(records,records)

    def test_provider_config_is_explicit_and_rejects_conflicts(self):
        from wm_replay.runner import provider
        with patch.dict(os.environ,{"OR_WM_ENABLE_THINKING":"0","OR_WM_THINKING_TOKEN_BUDGET":"illegal"}):
            p=provider({"model":"fixture"})
            self.assertTrue(p.enable_thinking)
            self.assertEqual(p.thinking_token_budget,2048)
            self.assertEqual(os.environ["OR_WM_THINKING_TOKEN_BUDGET"],"illegal")
        for config in ({"enable_thinking":False,"thinking_token_budget":2048},{"max_tokens":2048},
                       {"thinking_token_budget":True},{"timeout_s":0}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                provider(config)

    def test_invalid_response_keeps_usage_and_zero_extra_retries(self):
        with tempfile.TemporaryDirectory() as folder:
            body,req=self.body(2)
            item={"run_key":"invalid","sample_id":"s","group":"g","body":body,"request":req,
                  "control_hash":"c","request_hash":"r","user_hash":"u","labels":{}}
            def bad(*args):
                envelope=self.envelope(req)
                envelope["choices"][0]["message"]["content"]="not-json"
                envelope["choices"][0]["finish_reason"]="length"
                return json.dumps(envelope),.01
            result=execute_one(item,{"retries":3},Path(folder),call=bad)
            self.assertEqual(len(result["attempts"]),1)
            self.assertEqual(len(result["candidates"]),2)
            report=evaluate([result])["efficiency"]
            self.assertEqual(report["completion_tokens"]["sum"],40)
            self.assertEqual(report["non_reasoning_tokens"]["sum"],25)
            self.assertEqual(report["truncation_rate"],1)
            self.assertEqual(report["semantic_valid_rate"],0)

if __name__=="__main__":
    unittest.main()
