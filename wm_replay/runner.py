"""Build controls once, execute variants without changing frozen materials."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import re
import time
from urllib.error import URLError

from or_harness.world_model.provider import HttpChatProvider
from or_harness.world_model.contracts import CandidateRef
from or_harness.world_model.strategy_prediction import (
    build_joint_strategy_outcome_request, build_strategy_outcome_request, system_prompt_for_request)
from or_harness.world_model.request_budget import measure_request, strip_request_diagnostics
from or_harness.world_model.planner import PlanLimits, score_strategy_outcome_predictions
from . import transport, recorder
from .assets import Source
from .common import check_credentials, digest, finite, outside_source, read_json, rows, write_json, framework_identity, material_environment
from .context_builder import build
from .dataset import validate, verify_against_source
from .embedding import backend_from_config
from .fixed_request import bundles, vary


def output_path(config):
    return outside_source(config["output"],config.get("home"))


def provider(config):
    from unittest.mock import patch
    enabled=config.get("enable_thinking",True)
    budget=config.get("thinking_token_budget",2048 if enabled else None)
    if type(enabled) is not bool or (not enabled and budget is not None):
        raise ValueError("thinking switch conflicts with budget")
    maximum=config.get("max_tokens",12288)
    timeout=config.get("timeout_s",360)
    if type(maximum) is not int or maximum<=0 or not finite(timeout) or timeout<=0:
        raise ValueError("positive max_tokens and timeout_s required")
    if budget is not None and (type(budget) is not int or budget<0):
        raise ValueError("thinking_token_budget must be a non-negative integer or null")
    # Constructor reads its normal environment once; isolate Replay settings
    # from a caller's WM/host environment, then use the official wire builder.
    settings={"OR_WM_ENABLE_THINKING":"1" if enabled else "0",
              "OR_WM_THINKING_TOKEN_BUDGET":"" if budget is None else str(budget),
              "OR_WM_RESPONSE_FORMAT":config.get("response_format","json_schema"),
              "OR_WM_NO_RESPONSE_FORMAT":"0"}
    if config.get("tokenizer_path"):
        settings["OR_WM_TOKENIZER_PATH"]=config["tokenizer_path"]
    with patch.dict(os.environ,settings):
        value = HttpChatProvider(config.get("base_url", "https://offline.invalid"), config.get("model", "fixture"),
            os.environ.get(config.get("api_key_env", "OR_WM_API_KEY"), ""),
            timeout_s=timeout,max_output_tokens=maximum,temperature=config.get("temperature",.2))
    return value


def prepare(config, *, base_dir="."):
    check_credentials(config)
    if config.get("visibility","conservative-v1")!="conservative-v1":
        raise ValueError("unsupported visibility policy")
    output = output_path(config)
    output.mkdir(parents=True, exist_ok=True)
    identity = framework_identity(config.get("framework_commit"))
    config = {**config, "framework":identity}
    controls = []
    excluded = []
    with material_environment(config):
        if config.get("mode") == "fixed":
            samples = bundles(config["captures"])
            for item in samples:
                controls.append({**item, "control_hash":digest(item["body"])})
        elif config.get("mode") == "reconstructed":
            backend = backend_from_config(config.get("embedding") or {}, output / "cache/queries")
            with Source(config["home"]) as source:
                samples=rows(config["dataset"])
                verify_against_source(samples,source)
                for sample in samples:
                    errors = validate(sample)
                    if errors:
                        excluded.append({"sample_id":sample["sample_id"],"reasons":errors})
                        continue
                    context, visibility = build(source, sample, backend, output / "cache/contexts", config)
                    p = provider(config.get("provider") or {})
                    candidates = [CandidateRef.from_dict(item["candidate"]) for item in sample["candidates"]]
                    request = (build_strategy_outcome_request(context, candidates[0], provider=p) if len(candidates)==1 else
                               build_joint_strategy_outcome_request(context, candidates, provider=p))
                    if not request["request_size"]["sendable"]:
                        excluded.append({"sample_id":sample["sample_id"],"reasons":["request_over_budget"]})
                        write_json(output/"excluded"/(sample["sample_id"]+".json"),
                                   {"sample_id":sample["sample_id"], "reason":"request_over_budget","request_size":request["request_size"]})
                        continue
                    body = p.budget_payload(strip_request_diagnostics(request), system_prompt_for_request(request))
                    control = {"sample_id":sample["sample_id"], "body":body, "request":json.loads(body["messages"][1]["content"]),
                               "labels":{i["candidate_id"]:i["labels"]["values"] for i in sample["candidates"]},
                               "u_limits":sample.get("u_limits"), "control_hash":digest(body),
                               "asset_id":source.identity, "visibility":visibility}
                    controls.append(control)
                    if config.get("record_assets"):
                        recorder.record(output/"assets"/sample["sample_id"], context=context.to_dict(),
                                        visibility=visibility, request=request,
                                        evaluation={i["candidate_id"]:i.get("evaluation") for i in sample["candidates"]})
        else:
            raise ValueError("mode must be fixed or reconstructed")
        # Base controls are independent of execution groups and group order.
        for item in controls:
            path = output/"cache/requests"/(item["control_hash"]+".json")
            if not path.exists():
                write_json(path,item)
        groups = config.get("groups") or [{"name":"baseline"}]
        if any(not isinstance(g.get("name"),str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*",g["name"]) for g in groups):
            raise ValueError("group name must contain only letters, numbers, dots, underscores and hyphens")
        if len({g["name"] for g in groups}) != len(groups):
            raise ValueError("duplicate experiment group")
        allowed = {"name","system_prompt","model","thinking_token_budget","enable_thinking",
                   "max_tokens","temperature","top_p","seed"}
        for group in groups:
            if set(group)-allowed:
                raise ValueError("unsupported experiment group settings")
        requests = []
        for control in controls:
            for group in groups:
                body = vary(control["body"],group,base_dir)
                guard = provider(config.get("provider") or {})
                class CapturedBody:
                    budget_payload = staticmethod(lambda request,prompt:body)
                    count_request_tokens = guard.count_request_tokens
                    count_tokens = guard.count_tokens
                size = measure_request(control["request"], body["messages"][0]["content"], provider=CapturedBody())
                # Fixed-request experiments never trim or rewrite the captured user.
                from or_harness.world_model.request_budget import input_token_budget
                bound = input_token_budget(provider=guard)
                if size["tokens"] > bound["tokens"]:
                    raise ValueError("fixed request exceeds configured input allowance")
                run_key = digest([identity, control["control_hash"], body, config.get("provider"),group["name"],
                                  control.get("labels"), control.get("u_limits")])
                requests.append({"run_key":run_key, "group":group["name"], "sample_id":control["sample_id"],
                                 "body":body,"request":control["request"],"control_hash":control["control_hash"],
                                 "labels":control.get("labels") or {}, "u_limits":control.get("u_limits"),
                                 "input_measurement":size,"input_budget":bound,
                                 "request_hash":digest(body), "user_hash":digest(body["messages"][1]["content"])})
    # Configs contain environment variable names for secrets, never secret values.
    manifest={"version":"wm-replay-experiment/1","framework":identity,"mode":config["mode"],
              "configuration":config,"samples":len(controls),"requests":len(requests),
              "excluded":excluded,
              "controls":[{k:v for k,v in c.items() if k in ("sample_id","control_hash","asset_id","source_hash","visibility")}
                          for c in controls],
              "actual_groups":[{"sample_id":r["sample_id"],"group":r["group"],"run_key":r["run_key"],
                               "request_hash":r["request_hash"],"user_hash":r["user_hash"],
                               "model":r["body"].get("model"),"max_tokens":r["body"].get("max_tokens"),
                               "thinking_token_budget":r["body"].get("thinking_token_budget"),
                               "input_measurement":r["input_measurement"],"input_budget":r["input_budget"],
                               "system_hash":digest(r["body"]["messages"][0]["content"])} for r in requests]}
    write_json(output/"manifest.json",manifest)
    for r in requests:
        write_json(output/"requests"/(r["run_key"]+".json"),r["body"])
    return requests,manifest


def _u(predictions, limits, ids):
    required=("alpha","beta","gamma","cost_weights","cost_scales")
    if not limits or any(limits.get(k) is None for k in required):
        return None
    basis={k:limits[k] for k in required}
    scores=score_strategy_outcome_predictions(predictions,PlanLimits.from_dict(limits))
    valid=[(cid,s) for cid,s in zip(ids,scores) if s.utility is not None]
    if not valid:
        return None
    top=max(valid,key=lambda pair:pair[1].utility)[0]
    return {"basis_digest":digest(basis),"top1":top,"scores":[s.to_dict() for s in scores]}


def execute_one(item, config, output, *, call=None):
    directory=output/"results"/item["group"]/item["run_key"]
    result_path=directory/"result.json"
    if result_path.exists():
        saved=read_json(result_path)
        if saved.get("run_key")!=item["run_key"]:
            raise ValueError("result identity mismatch")
        if saved.get("state")=="completed":
            return saved
    timeout=float(config.get("provider",{}).get("timeout_s",360))
    retries=config.get("retries",0)
    if type(retries) is not int or not 0<=retries<=3:
        raise ValueError("retries must be an integer from 0 to 3")
    result={"run_key":item["run_key"],"sample_id":item["sample_id"],"group":item["group"],
            "control_hash":item["control_hash"],"request_hash":item["request_hash"],"user_hash":item["user_hash"]}
    previous = sorted(directory.glob("attempt-*.json")) if directory.exists() else []
    next_attempt = len(previous)
    if next_attempt > retries:
        if result_path.exists():
            return read_json(result_path)
        # An interrupted process may have saved its last attempt before its
        # result. Recover the receipt without issuing an unbudgeted request.
        result.update(state="failed", error="attempt budget exhausted before result settlement",
                      candidates=[{"candidate_id":cid,"labels":labels} for cid,labels in item["labels"].items()])
        write_json(result_path,result)
        return result
    for attempt in range(next_attempt,retries+1):
        raw=None
        elapsed=0
        started=time.monotonic()
        try:
            raw,elapsed=(call or transport.request)(item["body"],config.get("provider") or {})
            write_json(directory/f"attempt-{attempt}.json",{"raw_response":raw,"latency_s":elapsed,"request_hash":item["request_hash"]})
            envelope=json.loads(raw)
            message=(envelope.get("choices") or [{}])[0]
            result.update(usage=envelope.get("usage"), finish_reason=message.get("finish_reason"),
                          reasoning=(message.get("message") or {}).get("reasoning_content") or
                                    (message.get("message") or {}).get("reasoning"))
            predictions=transport.parse(envelope,item["request"])
            ids=[r["candidate_id"] for r in item["request"]["candidates"]] if item["request"].get("candidates") else ["candidate_0"]
            message=(envelope.get("choices") or [{}])[0]
            result.update(state="completed",timeout=False,latency_s=elapsed,usage=envelope.get("usage"),
                          finish_reason=message.get("finish_reason"),
                          reasoning=(message.get("message") or {}).get("reasoning_content") or (message.get("message") or {}).get("reasoning"),
                          candidates=[{"candidate_id":cid,"prediction":p.to_dict(),"labels":item["labels"].get(cid,{})}
                                      for cid,p in zip(ids,predictions)],
                          u=_u(predictions,item.get("u_limits"),ids))
            if any(p.status!="valid" for p in predictions):
                result["state"]="invalid"
            break
        except Exception as exc:
            result.update(state="failed",error=type(exc).__name__+": "+str(exc),
                          timeout=isinstance(exc,TimeoutError) or "timeout" in str(exc).lower(),
                          latency_s=time.monotonic()-started,candidates=[
                              {"candidate_id":cid,"labels":item["labels"].get(cid,{})} for cid in
                              ([r["candidate_id"] for r in item["request"].get("candidates") or []] or ["candidate_0"])])
            if raw is None:
                write_json(directory/f"attempt-{attempt}.json",{"error":result["error"],"timeout":result["timeout"],
                                                              "latency_s":result["latency_s"]})
            # A malformed answer is retained as one failed attempt, never repaired.
            if not isinstance(exc,(URLError,OSError,TimeoutError)):
                break
    result["attempts"] = []
    for path in sorted(directory.glob("attempt-*.json")):
        attempt = read_json(path)
        summary = {k:attempt[k] for k in ("latency_s","error","timeout") if k in attempt}
        if attempt.get("raw_response"):
            try:
                envelope=json.loads(attempt["raw_response"])
                summary["usage"]=envelope.get("usage")
                summary["finish_reason"]=(envelope.get("choices") or [{}])[0].get("finish_reason")
            except ValueError:
                summary["response_unreadable"]=True
        result["attempts"].append(summary)
    write_json(result_path,result)
    return result


def run(config, *, base_dir=".", call=None):
    output=output_path(config)
    output.mkdir(parents=True,exist_ok=True)
    concurrency=config.get("concurrency",2)
    if type(concurrency) is not int or not 1<=concurrency<=32:
        raise ValueError("concurrency must be 1..32")
    with (output/".run.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        requests,manifest=prepare(config,base_dir=base_dir)
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            results=list(executor.map(lambda item:execute_one(item,config,output,call=call),requests))
    from .evaluator import evaluate
    write_json(output/"evaluation.json",evaluate(results))
    return {"requests":len(results),"completed":sum(r["state"]=="completed" for r in results),
            "output":str(output)}
