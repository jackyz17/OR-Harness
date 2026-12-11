"""Frozen binary induction scheduling, durable work and factual receipts.

The solving agent continues the returned review work after settlement in
the same conversation. A job never calls a model or writes a method on the
agent's behalf. An optional runner can invoke the same native interfaces.
"""
from __future__ import annotations

import copy
import math
import re
import time

from or_harness.world_model.conditions import digest, get_value, put_value
from or_harness.world_model.induction_gate import meta_read, meta_write

HPLUS_VERSION = "wm-hplus-binary/1"
JOB_PREFIX = "hplus_job:"
MODES = ("auto", "hplus", "nohplus", "random", "frozen", "manual")
REVIEW_OUTCOMES = ("knowledge_submitted", "new_rule", "revised", "evidence_added", "already_covered",
                   "no_increment", "hypothesis_refuted", "insufficient_material")


def signal_from_payload(raw):
    block = raw if isinstance(raw, dict) else {}
    value = block.get("decision")
    valid = type(value) in (int, float) and value in (0, 1) and math.isfinite(value)
    state = "explicit" if valid else "missing" if "decision" not in block else "invalid"
    conditions = block.get("verification_conditions")
    conditions = conditions if isinstance(conditions, list) else []
    conditions = [{'condition':str(c['condition']),'check_basis':c.get('check_basis'),
                   'prediction_made':True,'fact_bound':False,'effect_verified':False}
                  for c in conditions if isinstance(c, dict) and c.get("condition")]
    claim = str(block.get("claim") or "")
    basis = block.get("basis") or []
    basis = [basis] if isinstance(basis, str) else basis if isinstance(basis, list) else []
    gaps = []
    if state != "explicit":
        gaps.append("decision " + state + "; schedule as 0, not an explicit negative")
    if valid and value == 1:
        if not claim.strip():
            gaps.append("learning hypothesis missing; positive still requires review")
        if not conditions:
            gaps.append("concrete verification missing; positive still requires review")
    elif not basis:
        gaps.append("reason missing")
    raw_value=repr(value) if type(value) is float and not math.isfinite(value) else copy.deepcopy(value)
    return {"version": HPLUS_VERSION, "decision": int(value) if valid else 0,
            "decision_status": state, "raw_decision": raw_value,
            "claim": claim, "basis": [str(x) for x in basis],
            "verification_conditions": conditions, "gaps": gaps,
            "legacy_assessment": block.get("assessment")}


def mode(harness):
    if harness.store.memory_freeze:
        return "frozen"
    configured = meta_read(harness.store, "induction_mode")
    return configured or "auto"


def configure(harness, value):
    if value not in MODES:
        raise ValueError("induction mode must be one of " + str(MODES))
    if harness.store.memory_freeze:
        if value != "frozen":
            raise ValueError("induction is disabled by the frozen memory boundary")
        return
    prior = meta_read(harness.store, "induction_mode")
    if value=='auto' and prior=='hplus':
        return
    if prior and prior != value and value != 'frozen':
        raise ValueError("induction mode is fixed per memory home; fork a separate control home")
    if value=='frozen' and any(j['state']=='pending' for j in jobs(harness)):
        raise ValueError('cannot freeze a library with pending required induction receipts')
    with harness.store.transaction():
        meta_write(harness.store, "induction_mode", value)


def formal(harness):
    return mode(harness) not in ("manual",) and (mode(harness) != "auto" or bool(
        meta_read(harness.store, "hplus_enabled")))


def freeze_signal(harness, prediction, context, request):
    """Only the first save defines the switch and its pre-result inputs."""
    if prediction.trace.model_info.get('call_state') == 'in_flight':
        return
    if mode(harness)=='auto':
        meta_write(harness.store,'induction_mode','hplus')
    signal = prediction.trace.model_info.setdefault("hplus", signal_from_payload(None))
    signal.setdefault("prediction_id", prediction.prediction_id)
    signal.setdefault("frozen_at", prediction.trace.created_at)
    signal.setdefault("snapshot_id", context.snapshot_id)
    signal.setdefault("context_id", context.context_id)
    signal.setdefault("family", (context.joint.profile or {}).get("family"))
    profile=context.joint.profile or {}
    signal.setdefault("structure", {k:copy.deepcopy(profile[k]) for k in ('problem_class','coupling') if k in profile})
    signal.setdefault("mode", mode(harness))
    # A baseline is needed for a prospective positive review and for control
    # branches that can review an explicit zero. Never retain the whole WM input.
    branch = signal['mode']
    needs_baseline = (branch in ('nohplus', 'random')
                      or branch in ('auto', 'hplus') and signal['decision'] == 1)
    if needs_baseline and not signal.get('source_snapshot_ref'):
        baseline = {"version": "hplus-baseline/1", "prediction_id": prediction.prediction_id,
            "context_id": context.context_id, "snapshot_id": context.snapshot_id,
            "task_id": prediction.candidate.task_id, "episode_id": prediction.candidate.episode_id,
            "family": signal.get('family'), "structure": copy.deepcopy(signal.get('structure') or {}),
            "created_at": signal['frozen_at'], "request_digest": digest(request),
            "hypothesis": (prediction.capability_gain.to_dict() if prediction.capability_gain else
                           {k: copy.deepcopy(signal[k]) for k in ('decision', 'claim', 'basis', 'verification_conditions')}),
            "coverage": {"knowledge_layers": copy.deepcopy(
                (context.snapshot.get('coverage') or {}).get('knowledge_layers') or {})}}
        signal['source_snapshot_ref'] = put_value(harness.store.conn, harness.store,
                                                  'hplus_baseline', baseline)
    if signal.get('source_snapshot_ref'):
        signal.setdefault('input_ref', signal['source_snapshot_ref'])
    if mode(harness) != "manual":
        meta_write(harness.store, "hplus_enabled", True)


def _release_unused_input(harness, prediction, job=None):
    """Release only new, unused baselines; legacy full inputs are not migrated."""
    signal = prediction.trace.model_info.get('hplus') or {}
    ref = signal.get('source_snapshot_ref')
    if not isinstance(ref, str) or not ref.startswith('hplus_baseline:'):
        return
    if job and job['state'] != 'skipped':
        return  # pending reviews and completed learning receipts retain their dependencies
    with harness.store.transaction() as conn:
        signal['released_input_digest'] = ref.split(':', 1)[1]
        signal['input_state'] = 'released_unused'
        signal.pop('input_ref', None)
        signal.pop('source_snapshot_ref', None)
        harness.strategy_predictions._save(prediction)
        if job:
            job['signal'] = copy.deepcopy(signal)
            job['control_snapshot_ref'] = None
            _save_job(harness, job)
        # These are actual recorded consumers, not potential future audit reads.
        # Do not scan old full feedback/input objects or reclaim legacy values.
        referenced = any(conn.execute(sql, args).fetchone() for sql, args in (
            ("SELECT 1 FROM contract_predictions WHERE instr(payload,?)>0 LIMIT 1", (ref,)),
            ("SELECT 1 FROM runtime_inputs WHERE instr(payload,?)>0 LIMIT 1", (ref,)),
            ("SELECT 1 FROM meta WHERE key LIKE 'hplus_job:%' AND instr(value,?)>0 LIMIT 1", (ref,)),
            ("SELECT 1 FROM condition_values WHERE kind IN "
             "('hplus_receipt','hplus_comparison','hplus_submission','hplus_result',"
             "'induction_material','rule_metadata','rule_fact','hplus_baseline') "
             "AND value_id<>? AND instr(payload,?)>0 LIMIT 1", (ref, ref))))
        if not referenced:
            conn.execute("DELETE FROM condition_values WHERE value_id=? AND kind='hplus_baseline'", (ref,))


def jobs(harness, *, task_id=None, episode_id=None):
    rows = harness.store.conn.execute("SELECT value FROM meta WHERE key LIKE ? ORDER BY key", (JOB_PREFIX + "%",))
    out = [harness.store.loads(r["value"]) for r in rows]
    return sorted([j for j in out if (task_id is None or j["task_id"] == str(task_id)) and
                   (episode_id is None or j["episode_id"] == episode_id)], key=lambda j: (j["created_at"], j["induction_id"]))


def get_job(harness, induction_id):
    return meta_read(harness.store, JOB_PREFIX + str(induction_id))


def resolve_episode(harness,task_id,episode_id,*,execution_id=None,finish_action_id=None):
    chosen=None
    if execution_id:
        chosen=next((a for a in harness.actions.query(task_id=task_id,action_type='execute_strategy') if a.linked_execution_id==execution_id),None)
        if chosen is None:raise ValueError('execution does not identify a real solving round of this task')
    if finish_action_id:
        finish=harness.actions.get(finish_action_id)
        if not finish or finish.action_type!='finish_task' or str(finish.task_id)!=str(task_id):
            raise ValueError('finish action does not belong to this task')
        if chosen and chosen.episode_id!=finish.episode_id:raise ValueError('execution and finish action select different episodes')
        chosen=finish
    if chosen:
        if episode_id is not None and episode_id!=chosen.episode_id:raise ValueError('episode conflicts with the selected real execution')
        return chosen.episode_id
    if episode_id is not None:return episode_id
    actions=[a for a in harness.actions.query(task_id=task_id,action_type='execute_strategy') if a.linked_execution_id]
    episodes={a.episode_id for a in actions}
    if not episodes:
        episodes={p.candidate.episode_id for p in harness.strategy_predictions.query(task_id=task_id)}
    if len(episodes)==1:return next(iter(episodes))
    if len(episodes)>1:
        choices=[{'episode':a.episode_id,'action_id':a.action_id,'execution_id':a.linked_execution_id,
                  'method':(a.params or {}).get('method') or (a.params or {}).get('strategy_id'),
                  'solver':(a.params or {}).get('solver')} for a in actions]
        raise ValueError('ambiguous episode: choose an existing solving round '+str(choices or sorted(str(e) for e in episodes)))
    return None


def _save_job(harness, job):
    previous=get_job(harness,job['induction_id'])
    if previous and previous['state']=='completed':
        if job.get('receipt_ref') not in (None,previous['receipt_ref']):
            raise ValueError('completed induction has a different immutable receipt')
        job.clear();job.update(previous)
        return
    meta_write(harness.store, JOB_PREFIX + job["induction_id"], job)


def _verification(record, signal):
    report = (record.execution_features or {}).get("task_check") or {}
    declared = report.get("hplus_verification") or []
    if isinstance(declared, dict):
        declared = [declared]
    result = []
    for index, condition in enumerate(signal.get("verification_conditions") or []):
        evidence = next((c for c in declared if isinstance(c, dict) and
            c.get("prediction_id") == signal.get("prediction_id") and c.get("condition_index") == index), {})
        refs = evidence.get("evidence_refs") or []
        def exists(ref):
            if not isinstance(ref,str):return False
            if ref.startswith('artifacts.'):
                artifact=((record.execution_features or {}).get('artifacts') or {}).get(ref.split('.',1)[1])
                return isinstance(artifact,dict) and bool(artifact.get('sha256'))
            if ref in ('task_check.checks','task_check.diffs','task_check.scope'):
                return bool(report.get(ref.split('.',1)[1]))
            return False
        supported=bool(isinstance(evidence.get('source'),str) and evidence['source'].strip() and
                       isinstance(refs,list) and refs and all(exists(ref) for ref in refs))
        state=evidence.get('state','unknown')
        if state not in ('checked','not_checked','unavailable','unknown'):state='unknown'
        result.append({"condition_index": index, "condition": condition["condition"],
            "state": state if supported else "unknown",
            'finding':evidence.get('finding'),
            "source": evidence.get("source"), "evidence_refs": refs,
            "reason": None if supported else "no sourced completion of the frozen verification"})
    return result


def schedule_episode(harness, task_id, episode_id):
    """Called before retention; idempotent by episode and bound prediction."""
    if harness.store.memory_freeze:
        return schedule_view([])
    scheduled, unobserved = [], []
    predictions = harness.strategy_predictions.query(task_id=task_id, episode_id=episode_id,exact_episode=True)
    for prediction in predictions:
        signal = (prediction.trace.model_info or {}).get("hplus")
        if not signal or signal.get("version") != HPLUS_VERSION:
            continue                         # old records keep their old protocol
        action_id = (prediction.trace.model_info or {}).get("bound_action_id")
        action = harness.actions.get(action_id) if action_id else None
        if (prediction.trace.model_info.get('execution_decision_required') and action and
                ((action.params or {}).get('prediction_id')!=prediction.prediction_id or
                 not (action.params or {}).get('scored_adoption'))):
            unobserved.append(prediction.prediction_id)
            _release_unused_input(harness, prediction)
            continue
        if not action or not action.linked_execution_id:
            unobserved.append(prediction.prediction_id)
            _release_unused_input(harness, prediction)
            continue
        execution_id = str(action.linked_execution_id)
        from or_harness.world_model.execution_policy import CONTRACT, prediction_policy, execution_actions
        chain_ids = [execution_id]
        if prediction_policy(prediction)["version"] == CONTRACT:
            from or_harness.world_model.implementation_facts import implementation_window, episode_actions
            window = implementation_window(prediction, episode_actions(harness, task_id, episode_id))
            if window["end"] is None or window.get("boundary_conflicts"):
                unobserved.append(prediction.prediction_id)
                continue
            chain_ids = [a.linked_execution_id for a in execution_actions(harness, prediction)
                         if a.linked_execution_id and a.ended_at is not None and a.ended_at <= window["end"]]
        actual_episode=action.episode_id
        identity = "ij_" + digest([str(task_id), actual_episode, prediction.prediction_id])[:24]
        existing = get_job(harness, identity)
        if existing:
            if existing['state'] == 'skipped':
                _release_unused_input(harness, prediction, existing)
            scheduled.append(existing)
            continue
        record = harness.bank.get(execution_id) or harness.bank.get_pending(execution_id)
        if record is None or record.source != "executed":
            unobserved.append(prediction.prediction_id)
            _release_unused_input(harness, prediction)
            continue
        from or_harness.strategy.rule_versions import _facts_ref
        selected = signal["decision"] == 1
        branch = signal.get("mode", mode(harness))
        if branch == "nohplus":
            selected = True
        elif branch == "random":
            allocation = meta_read(harness.store, "hplus_random_allocation") or []
            selected = str(task_id) in allocation
        elif branch == "frozen":
            selected = False
        elif branch == "manual":
            continue
        with harness.store.transaction() as conn:
            job = {"induction_id": identity, "version": HPLUS_VERSION,
                "task_id": str(task_id), "episode_id": actual_episode,
                "prediction_id": prediction.prediction_id, "signal": copy.deepcopy(signal),
                "solve_action_id": action.action_id, "execution_ids": chain_ids,
                "source_fact_ref": _facts_ref(harness, conn, record),
                "verification": _verification((harness.bank.get(chain_ids[-1]) or harness.bank.get_pending(chain_ids[-1])) if chain_ids else record, signal), "mode": branch,
                "selected": selected, "state": "pending" if selected else "skipped",
                "created_at": time.time(), "action_id": None, "receipt_ref": None,
                "control_snapshot_ref": signal.get("input_ref") if branch == "nohplus" and signal["decision"] == 0 else None}
            previous=get_job(harness,identity)
            if previous:job=previous
            else:
                if selected:
                    from or_harness.strategy.evidence_access import hold_execution
                    for own_id in chain_ids:
                        own_record = harness.bank.get(own_id) or harness.bank.get_pending(own_id)
                        if own_record is not None:
                            hold_execution(harness, identity, own_id, record=own_record)
                _save_job(harness,job)
            if job['state'] == 'skipped':
                _release_unused_input(harness, prediction, job)
        scheduled.append(job)
    return schedule_view(scheduled, unobserved)


def schedule_view(items, unobserved=()):
    pending = [j for j in items if j["state"] == "pending"]
    return {"version": HPLUS_VERSION, "jobs": items,
            "pending_ids": [j["induction_id"] for j in pending],
            "completed": not pending, "unobserved_prediction_ids": list(unobserved),
            "next_actions": [{"induction_id": j["induction_id"],
                "material": "orx induction-material --induction-id " + j["induction_id"],
                "complete": "orx induce --induction-id " + j["induction_id"] + " --submission JSON",
                "legacy_complete": "orx induce --induction-id " + j["induction_id"] + " --relation JSON --review JSON (advanced/compatibility)",
                "required": "one compact submission or a sourced insufficient_evidence review"} for j in pending],
            "handoff": "continue pending reviews with the same Agent in this conversation before completing the building stream"}


def require_job(harness, induction_id=None, *, task_id=None, material_id=None, allow_completed=False):
    if not formal(harness):
        return None
    if material_id and not induction_id:
        session = get_value(harness.store, material_id)
        induction_id = session.get("induction_id")
    elif material_id and induction_id and get_value(harness.store,material_id).get('induction_id') != induction_id:
        raise ValueError('material session belongs to a different induction job')
    active = getattr(harness, "_active_induction_job", None)
    induction_id = induction_id or (active or {}).get("induction_id")
    candidates = [get_job(harness, induction_id)] if induction_id else [
        j for j in jobs(harness, task_id=task_id) if j["state"] == "pending" and j["selected"]]
    if len(candidates) != 1 or not candidates[0]:
        raise ValueError("H+ building requires one positive executed induction job; pass --induction-id (inspect induction-status)")
    job = candidates[0]
    if task_id is not None and str(task_id) != job["task_id"]:
        raise ValueError("induction task does not match the triggering job")
    if not job["selected"] or (job["mode"] not in ("nohplus", "random") and job["signal"]["decision"] != 1):
        raise ValueError("H+=0 cannot authorize induction material or writes in the H+ branch")
    if job["state"] != "pending" and not (allow_completed and job["state"] == "completed"):
        raise ValueError("induction job is not pending")
    if mode(harness) == "frozen":
        raise ValueError("the strategy library is frozen for testing")
    return job


def submission_job(harness,induction_id,relations,submission_digest=None):
    if not formal(harness):return None
    declared={str(r['induction_id']) for r in relations or [] if r.get('induction_id')}
    if induction_id:declared.add(str(induction_id))
    material_ids={r['material_id'] for r in relations or [] if r.get('material_id')}
    for mid in material_ids:
        session=get_value(harness.store,mid)
        if not session.get('induction_id'):raise ValueError('material is not attached to a positive induction job')
        declared.add(session['induction_id'])
    if len(declared)>1:raise ValueError('conflicting induction IDs in submission/material: '+str(sorted(declared)))
    resolved=next(iter(declared),None)
    if resolved is None and submission_digest:
        previous=[j for j in jobs(harness) if j['state']=='completed' and (j.get('submission_digest')==submission_digest or
            j.get('submission_ref') and submission_fingerprint(**get_value(harness.store,j['submission_ref']))==submission_digest)]
        if len(previous)>1:raise ValueError('submission matches several completed reviews; choose its induction-id')
        if previous:resolved=previous[0]['induction_id']
    if resolved is None and relations:
        evidence={str(e if isinstance(e,str) else e.get('execution_id')) for r in relations for e in r.get('evidence') or []}
        candidates=[]
        for job in jobs(harness):
            if job['state']!='pending' or not job['selected']:continue
            shown=set(job['execution_ids'])
            for ref in material_sessions(harness,job):shown.update(get_value(harness.store,ref).get('shown_execution_ids') or [])
            if shown&evidence:candidates.append(job)
        if len(candidates)!=1:
            raise ValueError('submission evidence does not identify one positive triggering job; choose its induction-id')
        resolved=candidates[0]['induction_id']
    job=require_job(harness,resolved,allow_completed=True)
    for mid in material_ids:
        if mid not in material_sessions(harness,job):raise ValueError('material session was not delivered for this job: '+mid)
    return job


def material_sessions(harness,job):
    refs=list(job.get('material_sessions') or [])
    if not refs and job.get('material_ref'):
        saved=get_value(harness.store,job['material_ref'])
        if saved.get('material_id'):refs.append(saved['material_id'])
    return refs


def aggregate_material(harness,job):
    refs=material_sessions(harness,job)
    identities={};shown=list(job['execution_ids'])
    for ref in refs:
        session=get_value(harness.store,ref)
        if session.get('induction_id') not in (None,job['induction_id']):
            raise ValueError('material session belongs to another induction job')
        shown.extend(session.get('shown_execution_ids') or [])
        identities.update(session.get('identities') or {})
    from or_harness.strategy.evidence_access import resolve_execution
    from or_harness.strategy.evidence_views import task_identity
    for eid in shown:
        record=resolve_execution(harness,eid)
        if record:identities[eid]=task_identity(harness,record)
    value={'induction_id':job['induction_id'],'task_id':job['task_id'],'episode_id':job['episode_id'],
        'shown_execution_ids':list(dict.fromkeys(shown)),'identities':identities,'read_refs':refs}
    with harness.store.transaction() as conn:
        reference=put_value(conn,harness.store,'induction_material',value)
    return reference,value


def material_for_job(harness,job,builder,**kwargs):
    """Query current evidence every time; retain only delivered references."""
    job=get_job(harness,job['induction_id'])
    if job['state']=='completed':
        return {'material_assembled':False,'induction_id':job['induction_id'],'state':'completed',
                'receipt_ref':job['receipt_ref'],'receipt':get_value(harness.store,job['receipt_ref']),
                'material_ref':job.get('material_ref'),'material_read_refs':job.get('material_read_refs') or [],
                'evidence_ids':job.get('selected_execution_ids') or []}
    from or_harness.strategy.evidence_views import atomic
    gate={'state':'allow','source':'frozen_hplus','induction_id':job['induction_id'],
        'prediction_id':job['prediction_id'],'decision':job['signal']['decision'],
        'reason':'positive executed job requires one agent review',
        'hypothesis':atomic(job['signal'].get('claim'),job['signal'].get('input_ref'),450),
        'verification':atomic(job['signal'].get('verification_conditions'),job['signal'].get('input_ref'),450),
        'source_fact_ref':job['source_fact_ref'],'baseline_snapshot_ref':job['signal'].get('source_snapshot_ref')}
    if job.get('control_snapshot_ref') or (job['mode'] == 'nohplus' and job['signal']['decision'] == 0):
        kwargs['frozen_knowledge']=frozen_rules(harness,job)
        gate['knowledge_basis']='prediction-time snapshot'
    from or_harness.strategy.evidence_access import held_records
    baseline = frozen_rules(harness,job) if job['signal'].get('source_snapshot_ref') else None
    if baseline is None:
        gate['baseline_unavailable'] = 'prediction-time knowledge baseline was not saved; current knowledge cannot replace it'
    result=builder(harness,gate=gate,task_id=job['task_id'],seed_execution_ids=job['execution_ids'],
        retained_execution_ids=list(held_records(harness,job['induction_id'])),induction_id=job['induction_id'],
        episode_id=job['episode_id'],baseline_knowledge=baseline,**kwargs)
    with harness.store.transaction():
        current=get_job(harness,job['induction_id'])
        if current['state']=='completed':return result
        session=get_value(harness.store,result['material_id'])
        current['material_policy']='live-query/1'
        current['material_sessions']=list(dict.fromkeys(material_sessions(harness,current)+[result['material_id']]))
        current['selected_execution_ids']=list(dict.fromkeys((current.get('selected_execution_ids') or [])+session['shown_execution_ids']))
        _save_job(harness,current)
    return result


def reserve_action(harness, job):
    with harness.store.transaction():
        current=get_job(harness,job['induction_id'])
        if current['state']=='completed':job.clear();job.update(current);return
        job.clear();job.update(current)
        if current.get('action_id'):
            return
        maintenance = harness._begin_induce_action(None, False)
        job["action_id"] = maintenance["action_id"]
        job["knowledge_before"] = maintenance["knowledge_before"]
        job["maintenance_episode_id"] = maintenance["episode_id"]
        harness.actions.amend_action_params(job["action_id"], induction_id=job["induction_id"],
            capability_prediction_id=job["prediction_id"], source_execution_ids=job["execution_ids"])
        _save_job(harness, job)


def put_submission(harness,arguments,review):
    return put_value(harness.store.conn,harness.store,'induction_submission',{'arguments':arguments,'review':review})


def submission_fingerprint(arguments,review):
    # CLI supplies default flags; API callers may omit them. Both identify
    # the same review. Other payload differences remain explicit conflicts.
    canonical={k:v for k,v in arguments.items() if k!='dry_run' and v is not None and not (k=='force' and v is False)}
    return digest({'arguments':canonical,'review':review})


def submission_matches(harness,job,arguments,review):
    fingerprint=submission_fingerprint(arguments,review)
    if job.get('submission_digest')==fingerprint:return True
    if not job.get('submission_ref'):return False
    return submission_fingerprint(**get_value(harness.store,job['submission_ref']))==fingerprint


def submission_conflict(harness,job,arguments,review):
    original=get_value(harness.store,job['submission_ref']) if job.get('submission_ref') else {}
    old=original.get('arguments') or {}
    fields=['arguments.'+key for key in sorted(set(old)|set(arguments)) if key!='dry_run' and old.get(key)!=arguments.get(key)]
    if original.get('review')!=review:fields.append('review')
    return ValueError('completed induction submission conflicts in '+', '.join(fields or ['payload'])+
        '; reuse the original payload or inspect receipt '+str(job.get('receipt_ref')))


def validate_submission(harness, job, review=None, relations=None):
    """Read-only input validation shared by preview, submission and receipt."""
    if review is not None and not isinstance(review,dict):
        raise ValueError('review must be a JSON object')
    review = copy.deepcopy(review or {})
    if review.get('hypothesis_outcome','unknown') not in ('supported','refuted','unknown'):
        raise ValueError('review.hypothesis_outcome must be supported, refuted or unknown')
    if review.get('outcome') is not None and review['outcome'] not in REVIEW_OUTCOMES:
        raise ValueError('review.outcome: unknown induction review outcome; use '+', '.join(REVIEW_OUTCOMES))
    for key in ('conclusion','deviation_reason'):
        if review.get(key) is not None and not isinstance(review[key],str):
            raise ValueError('review.'+key+' must be text')
    from or_harness.world_model.hplus_support import validate_comparison
    from or_harness.strategy.rule_versions import validate_publication
    support={};cutoff=time.time()
    def check(comparison,field):
        if comparison is not None:
            supported,proof=validate_comparison(harness,job,comparison,cutoff,field=field)
            support[field]={'supported':supported,**proof}
    check(review.get('comparison'),'review.comparison')
    for index,relation in enumerate(relations or []):
        check(relation.get('mechanism_comparison'),f'relations[{index}].mechanism_comparison')
        try:validate_publication(relation.get('publication'))
        except ValueError as exc:raise ValueError(f'relations[{index}].{exc}') from exc
    return support


def complete(harness, job, result, review=None):
    submission=get_value(harness.store,job['submission_ref']) if job.get('submission_ref') else {}
    submitted=(submission.get('arguments') or {}).get('relations') or []
    validate_submission(harness,job,review,submitted)
    review = copy.deepcopy(review or {})
    action = harness.actions.get(job["action_id"])
    if not action or action.action_type != "induce" or not action.ended_at:
        raise ValueError("completion requires the actual finished induction action")
    source=set(job['execution_ids'])|set((action.outcome or {}).get('execution_ids') or [])
    material_id,material=aggregate_material(harness,job)
    source.update((job.get('submitted_execution_ids') or []))
    from or_harness.world_model.hplus_support import increment,freeze_comparison
    cutoff=time.time()
    review['comparison']=freeze_comparison(harness,job,review.get('comparison'),cutoff,field='review.comparison')
    updates=[]
    for index,row in enumerate(result.get('relations') or []):
        if not row.get('saved'):continue
        update={k:row.get(k) for k in ('version','body_ref','operation','new_version')}
        update['entry_id']=row['saved']
        declared=(submitted[index].get('mechanism_comparison') if index<len(submitted) else None)
        comparison=freeze_comparison(harness,job,declared,cutoff,
            field=f'relations[{index}].mechanism_comparison') if declared is not None else review.get('comparison')
        update['increment']=increment(harness,job,update,comparison)
        update['substantive']=update['increment']['substantive']
        updates.append(update)
    from or_harness.strategy.evidence_access import resolve_execution
    trigger=resolve_execution(harness,job['execution_ids'][0])
    if trigger:
        job['verification'] = _verification(trigger,job['signal'])
    conclusion = review.get("conclusion") or ("short rules submitted for existing validation" if updates else "review completed without a new rule")
    fact = {"induction_id": job["induction_id"], "prediction_id": job["prediction_id"],
        "solve_action_id": job["solve_action_id"], "induction_action_id": job["action_id"],
        "mode": job["mode"], "decision": job["signal"]["decision"],
        "input_ref": job["signal"].get("input_ref"), "material_id": material_id, "material_read_refs":material.get("read_refs") or [],
        'baseline_snapshot_ref':job['signal'].get('source_snapshot_ref'),
        "source_execution_ids": sorted(source), "source_fact_ref": job["source_fact_ref"],
        "verification": job["verification"], "rule_updates": updates,
        "outcome": review.get("outcome") or ("knowledge_submitted" if updates else "insufficient_material"),
        "conclusion": str(conclusion), "hypothesis_outcome": review.get("hypothesis_outcome", "unknown"),
        "comparison": review.get("comparison"), "deviation_reason": review.get("deviation_reason"),
        "created_at": time.time(), "observation_rule_version":"wm-hplus-review/2"}
    # Minimal direct-support facts belong to the receipt even when they were
    # never shown on a material page or used as a rule's seed evidence.
    comparisons=[review.get('comparison')]+[
        get_value(harness.store,u['increment']['comparison_ref']) for u in updates]
    fact['support_fact_refs']={r['execution_id']:r['fact_ref'] for comp in comparisons if comp
        for r in (comp.get('support_snapshot') or {}).values() if r.get('fact_ref')}
    fact['source_execution_ids']=sorted(source | set(fact['support_fact_refs']))
    job["receipt_ref"] = put_value(harness.store.conn, harness.store, "hplus_receipt", fact)
    from or_harness.strategy.rule_versions import append_event
    for update in updates:
        append_event(harness.store,update['entry_id'],update['version'],'learning_review',data={
            'induction_id':job['induction_id'],'receipt_ref':job['receipt_ref'],
            'comparison_ref':update['increment']['comparison_ref'],'support_fact_refs':fact['support_fact_refs']})
    job["state"] = "completed"
    result["induction_receipt"] = {**fact, "receipt_ref": job["receipt_ref"]}
    stored_result = {key: value for key, value in result.items()
                     if key != "induction_receipt"}
    stored_result["receipt_ref"] = job["receipt_ref"]
    job["result_ref"] = put_value(harness.store.conn, harness.store, "hplus_result", stored_result)
    _save_job(harness, job)
    from or_harness.strategy.evidence_access import release_hold
    release_hold(harness,job['induction_id'])
    return fact


def completed_result(harness, job):
    """Expand a completed result without rewriting older embedded receipts."""
    result = copy.deepcopy(get_value(harness.store, job["result_ref"]))
    if "induction_receipt" not in result:
        receipt_ref = result.pop("receipt_ref", job.get("receipt_ref"))
        if not receipt_ref:
            raise ValueError("completed induction result has no receipt reference")
        result["induction_receipt"] = {
            **get_value(harness.store, receipt_ref), "receipt_ref": receipt_ref}
    return result


def receipt_observation(harness, job, *, as_of=None):
    from or_harness.world_model.hplus_support import observation
    return observation(harness,job,time.time() if as_of is None else as_of)


def frozen_rules(harness, job):
    """Control reviewers see the library at prediction, not later additions."""
    from or_harness.core.schema import StrategicEntry
    reference = job['signal'].get('source_snapshot_ref')
    if not reference:
        raise ValueError('prediction-time knowledge baseline was released or not saved; current knowledge cannot replace it')
    snapshot=get_value(harness.store, reference)
    layers=(snapshot.get('coverage') or {}).get('knowledge_layers') or {}
    out=[]
    for layer in ('verified','legacy_unknown','unverified'):
        for frozen in layers.get(layer) or []:
            data=copy.deepcopy(frozen)
            data['pattern']={'predicates':data.get('predicates') or {}}
            data['verification']={'state':data.get('verification_state') or 'unverified'}
            rule=data.get('rule') or {}
            if rule.get('body_ref'):
                rule['body']=get_value(harness.store,rule['body_ref'])
            out.append(StrategicEntry.from_dict(data))
    return out


def feedback(harness, *, task=None, budget_chars=None, as_of=None):
    """Select up to four relevant settled facts; the full WM request trims.

    budget_chars remains accepted for older callers, without pre-clipping
    selected rows. Receipt eligibility, ranking and projection are unchanged.
    """
    from or_harness.strategy.evidence_views import atomic
    cutoff = time.time() if as_of is None else as_of
    task = task or {}
    family = task.get("family")
    def words(text):
        english=set(re.findall(r'[a-z0-9_]+',str(text).lower()))
        chinese=re.findall(r'[\u4e00-\u9fff]+',str(text))
        return english|{s[i:i+2] for s in chinese for i in range(len(s)-1)}
    text=words(str(task.get("text") or task.get("description") or ""))
    from or_harness.profiling.profiler import profile_task
    current=profile_task(task).to_dict() if task.get('task_id') and task.get('family') else {}
    candidates = []
    for job in jobs(harness):
        if job["created_at"] >= cutoff or job["state"] != "completed":
            continue
        signal = job["signal"]
        if family and signal.get("family") != family:
            continue
        observation = receipt_observation(harness, job, as_of=cutoff)
        receipt = observation.get("receipt")
        if not receipt:
            continue
        overlap=len(text & words(signal.get('claim','')))
        structure=signal.get('structure') or {}
        class_match=bool(current.get('problem_class') not in (None,'unknown') and
                         current.get('problem_class')==structure.get('problem_class'))
        candidates.append((overlap+3*class_match, receipt["created_at"], job, observation))
    candidates.sort(key=lambda x: (x[0]>0,x[3]['label'] is not None,x[0],x[1]),reverse=True)
    out = {"feedback_version": HPLUS_VERSION, "as_of": cutoff, "n_applicable": len(candidates),
           "settled_examples": [], "support": "agent learning conclusions supported by valid cited facts; publication is a separate decision"}
    for _, _, job, observation in candidates:
        receipt = observation["receipt"]
        row = {"prediction_id": job["prediction_id"], "decision": job["signal"]["decision"],
               "decision_status": job["signal"]["decision_status"],
               "hypothesis": atomic(job["signal"]["claim"], job["signal"].get("input_ref"), 320),
               "facts": {"execution_ids": receipt["source_execution_ids"][:4], "source_fact_ref": receipt["source_fact_ref"],
                         "verification": atomic(observation.get("verification",receipt["verification"])[:1],job['receipt_ref'],400)},
               "conclusion": atomic(receipt["conclusion"], job["receipt_ref"], 320),
               "label": observation["label"], "verification_state": observation["verification_state"],
               "hypothesis_outcome": observation["hypothesis_outcome"],
               "observation_basis":observation.get("observation_basis"),
               "deviation_reason": atomic(receipt.get("deviation_reason"), job["receipt_ref"], 160),
               "rule_versions": [{k:u.get(k) for k in ("entry_id","version","operation","substantive")} for u in receipt["rule_updates"][:2]], "receipt_ref": job["receipt_ref"]}
        out["settled_examples"].append(row)
        if len(out["settled_examples"])>=4:break
    out["n_included"] = len(out["settled_examples"])
    return out
