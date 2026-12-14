"""Metrics over observed labels. All signal qualification comes from Harness."""
from collections import defaultdict
import math

from or_harness.world_model.contracts import StrategyOutcomePrediction, R_CONVENTION
from .common import finite


def predicted_values(raw):
    p = StrategyOutcomePrediction.from_dict(raw)
    if p.status != "valid":
        return {}
    values = {}
    if p.benefit and p.benefit.value is not None:
        from or_harness.world_model.contracts import FAITHFUL_G_METRIC, FAITHFUL_G_OBSERVATION_VERSION
        if p.benefit.metric == FAITHFUL_G_METRIC and p.benefit.observation_rule_version == FAITHFUL_G_OBSERVATION_VERSION:
            values["G"] = p.benefit.value
    if p.cost and p.cost.scope == "remaining_to_candidate_end":
        for d in ("remaining_latency_s", "output_tokens", "tool_calls", "retries"):
            if d in p.cost.measured and finite(getattr(p.cost.expected, d, None)):
                values["C." + d] = getattr(p.cost.expected, d)
    for event in p.risk.events if p.risk else []:
        if event.event in R_CONVENTION["events"] and finite(event.probability):
            values["R." + event.event] = event.probability
    return values


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        for k in order[i:j]:
            result[k] = (i + j - 1) / 2
        i = j
    return result


def correlation(a, b):
    x, y = ranks(a), ranks(b)
    n = len(x)
    if n < 2:
        return {"value": None, "reason": "fewer_than_two_pairs"}
    mx, my = sum(x) / n, sum(y) / n
    vx, vy = sum((v - mx)**2 for v in x), sum((v - my)**2 for v in y)
    if vx == 0 or vy == 0:
        return {"value": None, "reason": "constant_rank"}
    return {"value": sum((u - mx)*(v - my) for u, v in zip(x, y)) / math.sqrt(vx*vy), "reason": None}


def metric(pairs, binary):
    n = len(pairs)
    if not n:
        return {"n": 0, "reason": "no_comparable_predictions"}
    y = [v[0] for v in pairs]
    p = [v[1] for v in pairs]
    if binary:
        pos, neg = sum(y), n - sum(y)
        score = ranks(p)
        auc = (sum(score[i] + 1 for i in range(n) if y[i] == 1) - pos*(pos+1)/2) / (pos*neg) if pos and neg else None
        rate = pos / n
        bins = []
        for b in range(10):
            data = [(a, v) for a, v in pairs if min(9, int(v*10)) == b]
            if data:
                bins.append({"bin": b, "n": len(data), "mean_prediction": sum(v for _,v in data)/len(data),
                             "observed_rate": sum(a for a,_ in data)/len(data)})
        return {"n": n, "auc": auc, "auc_reason": None if auc is not None else "missing_positive_or_negative_class",
                "brier": sum((a-v)**2 for a,v in pairs)/n, "observed_rate":rate,
                "empirical_base_rate_brier":sum((a-rate)**2 for a in y)/n,
                "baseline_scope":"same evaluation subset empirical reference, not a fitted forecast",
                "calibration":bins}
    high = sorted(y)[max(0, math.ceil(n*.9)-1)]
    tail = [(a,v) for a,v in pairs if a >= high]
    return {"n":n, "mae":sum(abs(a-v) for a,v in pairs)/n, "signed_bias":sum(v-a for a,v in pairs)/n,
            "spearman":correlation(y,p), "tail_actual_threshold_p90":high, "tail_n":len(tail),
            "tail_mae":sum(abs(a-v) for a,v in tail)/len(tail),
            "tail_mean_underprediction":sum(max(0,a-v) for a,v in tail)/len(tail)}


def evaluate(records):
    groups={r.get("group","baseline") for r in records}
    if len(groups)>1:
        return {"groups":{g:evaluate([r for r in records if r.get("group","baseline")==g])
                          for g in sorted(groups)},"requests":len(records)}
    available, pairs, complete, unlabeled = defaultdict(int), defaultdict(list), 0, 0
    efficiency = {"requests":len(records), "success":0, "timeout":0, "truncated":0, "semantic_valid":0}
    tokens = defaultdict(list)
    actual_attempts, candidates = 0, 0
    for record in records:
        efficiency["success"] += record.get("state") == "completed"
        efficiency["timeout"] += record.get("timeout", False)
        efficiency["truncated"] += record.get("finish_reason") == "length"
        attempts = record.get("attempts") or [record]
        actual_attempts += len(attempts)
        for attempt in attempts:
            usage = attempt.get("usage") or {}
            for k in ("prompt_tokens", "completion_tokens"):
                if finite(usage.get(k)):
                    tokens[k].append(usage[k])
            thinking = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            if finite(thinking):
                tokens["reasoning_tokens"].append(thinking)
                if finite(usage.get("completion_tokens")) and usage["completion_tokens"]>=thinking:
                    tokens["non_reasoning_tokens"].append(usage["completion_tokens"] - thinking)
            if finite(attempt.get("latency_s")):
                tokens["latency_s"].append(attempt["latency_s"])
        for item in record.get("candidates") or []:
            candidates += 1
            labels = item.get("labels") or {}
            pred = predicted_values(item["prediction"]) if item.get("prediction") else {}
            efficiency["semantic_valid"] += item.get("prediction", {}).get("status") == "valid"
            if not labels:
                unlabeled += 1
            if all(key in labels for key in ("G", "R.implementation_failure", "C.output_tokens", "C.remaining_latency_s", "C.tool_calls", "C.retries")):
                complete += 1
            for key, value in labels.items():
                available[key] += 1
                if key in pred and finite(pred[key]):
                    pairs[key].append((value, pred[key]))
    return {"signals":{k:{**metric(pairs[k], k == "G" or k.startswith("R.")),
                        "labels_available":n, "prediction_coverage":len(pairs[k])/n}
                       for k,n in available.items()},
            "unlabeled_candidates":unlabeled, "complete_label_intersection":complete,
            "efficiency":{**efficiency, "actual_attempts":actual_attempts,"candidates":candidates,
                          "semantic_valid_rate":efficiency["semantic_valid"]/candidates if candidates else None,
                          "timeout_rate":efficiency["timeout"]/len(records) if records else None,
                          "truncation_rate":efficiency["truncated"]/len(records) if records else None,
                          **{k:{"n":len(v),"sum":sum(v),"mean":sum(v)/len(v)} for k,v in tokens.items()}}}


def compare(a, b):
    if any(len({r.get("group","baseline") for r in records})>1 for records in (a,b)):
        raise ValueError("select one experiment group directory on each side for paired comparison")
    def index(records):
        return {(r["sample_id"], item["candidate_id"]):(item.get("labels") or {}, predicted_values(item["prediction"]))
                for r in records for item in r.get("candidates") or [] if item.get("prediction")}
    left, right = index(a), index(b)
    paired = defaultdict(lambda: [[],[]])
    for key in left.keys() & right.keys():
        truth, lp = left[key]
        other, rp = right[key]
        if truth != other:
            raise ValueError("paired comparison has different labels")
        for signal in truth.keys() & lp.keys() & rp.keys():
            paired[signal][0].append((truth[signal], lp[signal]))
            paired[signal][1].append((truth[signal], rp[signal]))
    by_sample_a, by_sample_b = {r["sample_id"]:r for r in a}, {r["sample_id"]:r for r in b}
    decision_pairs = [(by_sample_a[k].get("u"), by_sample_b[k].get("u"))
                      for k in by_sample_a.keys() & by_sample_b.keys()]
    valid_u = [(x,y) for x,y in decision_pairs if x and y and x.get("basis_digest") == y.get("basis_digest")]
    return {"left":evaluate(a), "right":evaluate(b), "paired_intersection":{
        k:{"n":len(x), "left":metric(x,k=="G" or k.startswith("R.")), "right":metric(y,k=="G" or k.startswith("R."))}
        for k,(x,y) in paired.items()},
        "u":{"comparable_decisions":len(valid_u),
             "top1_flips":sum(x["top1"] != y["top1"] for x,y in valid_u),
             "interpretation":"forecast ranking changes only; unexecuted candidates have no observed benefit"}}
