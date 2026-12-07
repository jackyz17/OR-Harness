"""Full-request-only budgets and lossless R projection; no model services."""
import copy
import json
import os
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from or_harness.world_model.request_budget import (
    apply_provider_block_budgets, deduplicate_joint_material,
    enforce_full_request_budget, input_token_budget, measure_request,
    resolve_joint_material,
)
from or_harness.world_model.history_retrieval import _r_case, _r_case_defaults
from or_harness.world_model.provider import HttpChatProvider


def request(n=5, width=1000):
    cases = [{"execution_id":"ex"+str(i),"evaluation_id":"ev"+str(i),
              "relevance":"similar_execution","work":{"steps":["work "+"x"*width]},
              "events":{"implementation_failure":{"label":i%2}}} for i in range(n)]
    return {"prediction_protocol":"wm-so/1", "request_kind":"strategy_outcome_prediction",
        "candidate":{"task_id":"t","method":{"steps":["solve"]}},
        "prediction_context":{"joint_problem":{"text":"original task"},
            "implementation_r_evidence":{"cases":copy.deepcopy(cases),"selection":{"n_pool":60,"n_condition_relevant":n}},
            "cost_evidence":{"cases":[{**copy.deepcopy(c),"grade":"strict"}for c in cases],
                "reference_coverage":{"strict":{"n_cases_available":n}}},
            "g_candidate_evidence":{"cases":copy.deepcopy(cases),"selection":{"n_pool":60,"n_condition_relevant":n}},
            "prediction_execution_pairs":{"n_pairs_available":n,"pairs":copy.deepcopy(cases)},
            "retrieval_evidence":{"n_hits":n,"channels_run":["semantic"],
                "hits":[{"identity":"strategic_knowledge:k"+str(i),"evidence_id":"k"+str(i),"content":{"body":"rule "+"x"*width}}for i in range(n)]}}}


class TestUnifiedMaterialBudget(unittest.TestCase):
    def setUp(self):
        self.env=patch.dict(os.environ,{"OR_HARNESS_INPUT_BUDGET_TOKENS":"100000",
            "OR_HARNESS_HISTORY_FEEDBACK_CHARS":"10","OR_HARNESS_GCR_EVIDENCE_CHARS":"10",
            "OR_HARNESS_NONCORE_CHARS":"10"})
        self.env.start();self.addCleanup(self.env.stop)

    def test_default_is_100k_effective_input_and_output_is_independent(self):
        with patch.dict(os.environ,{"OR_HARNESS_INPUT_BUDGET_TOKENS":""}):
            provider=HttpChatProvider('http://unused','Qwen3.8-27B','',max_output_tokens=12288)
            for n in (1,2,3):
                b=input_token_budget(candidate_count=n,provider=provider)
                self.assertEqual(b['tokens'],100000)
                self.assertEqual(b['reserved_output_tokens'],12288)
                self.assertEqual(b['total_context_tokens'],112288)
            self.assertEqual(provider.max_output_tokens,12288)

    def test_configured_input_and_invalid_configuration(self):
        with patch.dict(os.environ,{'OR_HARNESS_INPUT_BUDGET_TOKENS':'12345'}):
            self.assertEqual(input_token_budget()['tokens'],12345)
        for value in ('0','-1','NaN','inf','1.5','wrong'):
            with self.subTest(value=value),patch.dict(os.environ,{'OR_HARNESS_INPUT_BUDGET_TOKENS':value}):
                with self.assertRaises(ValueError):input_token_budget()

    def test_no_local_ceilings_when_input_fits(self):
        r=request(10,2000);before=copy.deepcopy(r)
        self.assertEqual(apply_provider_block_budgets(copy.deepcopy(r)),before)
        size=enforce_full_request_budget(r,'system')
        self.assertTrue(size['sendable']);self.assertEqual(size['n_trim_stages'],0)
        for key in ('implementation_r_evidence','cost_evidence','g_candidate_evidence'):
            self.assertEqual(r['prediction_context'][key]['cases'],before['prediction_context'][key]['cases'])
        self.assertEqual(len(r['prediction_context']['prediction_execution_pairs']['pairs']),10)
        self.assertEqual(len(r['prediction_context']['retrieval_evidence']['hits']),10)

    def test_slight_overflow_removes_one_row_not_a_block(self):
        r=request(5,3000);initial=measure_request(r,'system')['tokens']
        with patch.dict(os.environ,{'OR_HARNESS_INPUT_BUDGET_TOKENS':str(initial-100)}):
            size=enforce_full_request_budget(r,'system')
        self.assertTrue(size['sendable']);self.assertEqual(size['n_trim_stages'],1)
        self.assertEqual(sum(row['trimmed_count'] for row in size['material_delivery'].values()),1)
        self.assertTrue(size['trimming'][0]['removed_reference'])
        for key in ('implementation_r_evidence','cost_evidence','g_candidate_evidence','prediction_execution_pairs','retrieval_evidence'):
            field='pairs'if key=='prediction_execution_pairs'else'hits'if key=='retrieval_evidence'else'cases'
            self.assertGreaterEqual(len(r['prediction_context'][key][field]),4)

    def test_core_overrun_refused_without_altering_task_or_candidate(self):
        r=request();r['prediction_context']['joint_problem']['text']='protected '*1000
        before=copy.deepcopy(r)
        with patch.dict(os.environ,{'OR_HARNESS_INPUT_BUDGET_TOKENS':'100'}):
            size=enforce_full_request_budget(r,'system')
        self.assertFalse(size['sendable']);self.assertEqual(size['over_budget']['reason'],'protected_core_exceeds_input_budget')
        self.assertEqual(r['candidate'],before['candidate'])
        self.assertEqual(r['prediction_context']['joint_problem'],before['prediction_context']['joint_problem'])

    def test_count_mismatch_is_explicit_and_no_false_hits_survive(self):
        r=request(0);r['prediction_context']['retrieval_evidence']['n_hits']=7
        size=enforce_full_request_budget(r,'system')
        block=size['material_delivery']['shared:retrieval_evidence']
        self.assertEqual(r['prediction_context']['retrieval_evidence']['n_hits'],0)
        self.assertTrue(block['reported_count_mismatch']);self.assertEqual(block['available_count'],7)
        self.assertEqual(block['delivered_count'],0)

    def test_no_history_degradation_and_trimming_are_separate_states(self):
        r=request(0);r['prediction_context']['retrieval_evidence']['degraded']=[{'reason':'backend unavailable'}]
        size=enforce_full_request_budget(r,'system')
        self.assertEqual(size['material_delivery']['shared:retrieval_evidence']['state'],'retrieval_degraded')
        self.assertEqual(size['material_delivery']['shared:g_candidate_evidence']['state'],'no_relevant_evidence')

    def test_retrieval_trim_keeps_counts_and_channel_refs_in_sync(self):
        r=request(3,10);ctx=r['prediction_context'];ctx.pop('cost_evidence');ctx.pop('g_candidate_evidence');ctx.pop('implementation_r_evidence');ctx.pop('prediction_execution_pairs')
        block=ctx['retrieval_evidence']
        for row in block['hits']:row['content']['body']='r'*3000
        block['semantic']={'strategic_knowledge':[{'entry_id':'k'+str(i)}for i in range(3)]}
        initial=measure_request(r,'')['tokens']
        with patch.dict(os.environ,{'OR_HARNESS_INPUT_BUDGET_TOKENS':str(initial-100)}):size=enforce_full_request_budget(r,'')
        self.assertEqual(block['n_hits'],2);self.assertEqual(len(block['semantic']['strategic_knowledge']),2)
        self.assertEqual(sum(block['evidence_classes'].values()),2)
        self.assertEqual(size['material_delivery']['shared:retrieval_evidence']['trimmed_count'],1)

    def test_published_pair_counts_separate_filter_display_and_budget_removal(self):
        r=request(4,100)
        ctx=r['prediction_context']
        ctx['history_retrieval']={'degraded':[{'reason':'history channel failed'}]}
        pairs=ctx['prediction_execution_pairs']
        pairs.update(n_pairs_total=77,n_pairs_available=8)
        size=enforce_full_request_budget(r,'')
        row=size['material_delivery']['shared:prediction_execution_pairs']
        self.assertEqual((row['available_count'],row['filtered_count'],row['selected_count'],row['delivered_count']),(77,8,4,4))
        self.assertEqual(row['selection_omitted_count'],4)
        self.assertEqual(row['trimmed_count'],0)
        self.assertEqual(row['degraded'],[])

    def test_cost_delivery_counts_use_shared_pool_and_comparable_population(self):
        r=request(3,100)
        ctx=r['prediction_context']
        ctx['history_retrieval']={'accounting':{'pool_size':60},'queries':['problem','candidate:0']}
        ctx['cost_evidence']['reference_coverage']={
            'strict':{'n_cases_available':4},'broader_reference':{'n_cases_available':8}}
        size=enforce_full_request_budget(r,'')
        row=size['material_delivery']['shared:cost_evidence']
        self.assertEqual((row['available_count'],row['filtered_count'],row['selected_count'],row['delivered_count']),(60,12,3,3))
        self.assertEqual(row['selection_omitted_count'],9)
        self.assertEqual(row['channels'],['problem','candidate:0'])

    def test_joint_shared_references_and_candidate_identity_survive(self):
        ctx=request(3,2000)['prediction_context']
        r={'prediction_protocol':'wm-so-joint/1','request_kind':'joint_strategy_outcome_prediction','prediction_context':{},
           'candidates':[{'candidate_id':'candidate_'+str(i),'candidate':{'solver':str(i),'method':{'steps':['real work']}},'prediction_context':copy.deepcopy(ctx)}for i in range(2)]}
        identities=[copy.deepcopy(c['candidate'])for c in r['candidates']]
        deduplicate_joint_material(r)
        self.assertTrue(r['shared_history'])
        initial=measure_request(r,'')['tokens']
        with patch.dict(os.environ,{'OR_HARNESS_INPUT_BUDGET_TOKENS':str(initial-100)}):size=enforce_full_request_budget(r,'')
        self.assertTrue(size['sendable'])
        self.assertEqual([c['candidate']for c in r['candidates']],identities)
        for row in r['candidates']:resolve_joint_material(row['prediction_context'],r['shared_history'])
        for row in size['material_delivery'].values():self.assertGreaterEqual(row['delivered_count'],0)

    def test_pair_metadata_tracks_only_budget_removal_not_display_caps(self):
        r=request(4,3000);ctx=r['prediction_context']
        for key in ('cost_evidence','g_candidate_evidence','implementation_r_evidence','retrieval_evidence'):ctx.pop(key)
        block=ctx['prediction_execution_pairs'];block['n_pairs_selected']=6
        block['display_capped']={'dropped_for_display':2}
        initial=measure_request(r,'')['tokens']
        with patch.dict(os.environ,{'OR_HARNESS_INPUT_BUDGET_TOKENS':str(initial-100)}):size=enforce_full_request_budget(r,'')
        self.assertEqual(len(block['pairs']),3)
        self.assertEqual(block['n_pairs_provider_dropped'],1)
        self.assertEqual(block['n_pairs_omitted'],1)
        self.assertEqual(size['material_delivery']['shared:prediction_execution_pairs']['trimmed_count'],1)

    def test_noncore_dictionary_is_a_delivered_block_not_zero_hits(self):
        r=request(0);r['prediction_context']['harness_capability']={'source':{'status':'observed'}}
        size=enforce_full_request_budget(r,'')
        row=size['material_delivery']['shared:harness_capability']
        self.assertEqual((row['selected_count'],row['delivered_count'],row['count_unit']),(1,1,'block'))


class TestHplusAndKnowledgeMaterials(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {
            'OR_HARNESS_INPUT_BUDGET_TOKENS': '100000',
            'OR_HARNESS_NONCORE_CHARS': '10',
        })
        self.env.start()
        self.addCleanup(self.env.stop)

    def hplus(self, n=4, width=1000):
        return {'n_applicable': 9, 'n_included': n,
                'settled_examples': [
                    {'prediction_id': 'hp' + str(i), 'decision': 1, 'label': i % 2,
                     'observation_basis': {'facts': 'real work ' * width}}
                    for i in range(n)]}

    def knowledge_request(self, *, hits=0, inventory=None, degraded=False):
        r = request(hits, 100)
        ctx = r['prediction_context']
        block = ctx['retrieval_evidence']
        block['semantic'] = {'status': 'degraded' if degraded else 'ok',
                             'strategic_knowledge': [{'entry_id': 'k' + str(i)} for i in range(hits)]}
        if inventory is not None:
            ctx['capability_version'] = {'knowledge_content': {
                'knowledge_entries': inventory, 'inventory_scope': 'frozen_bank'}}
        if degraded:
            block['degraded'] = [{'part': 'retrieval.semantic.strategic_knowledge',
                                   'reason': 'index unavailable'}]
        return r

    def test_hplus_selection_has_only_structural_cap_not_local_character_clipping(self):
        from or_harness.world_model.hplus import feedback
        jobs, observations = [], {}
        for i in range(6):
            jobs.append({'created_at': i, 'state': 'completed', 'prediction_id': 'p' + str(i),
                         'receipt_ref': 'receipt:' + str(i),
                         'signal': {'family': 'allocation', 'decision': 1, 'decision_status': 'explicit',
                                    'claim': 'allocation method', 'structure': {}}})
            observations['p' + str(i)] = {
                'receipt': {'created_at': i, 'source_execution_ids': ['ex' + str(i)],
                            'source_fact_ref': 'fact:' + str(i), 'verification': [],
                            'conclusion': 'supported', 'deviation_reason': None, 'rule_updates': []},
                'label': 1, 'verification_state': 'agent_supported_increment',
                'hypothesis_outcome': 'supported', 'observation_basis': {'facts': 'evidence' * 1500}}
        with patch('or_harness.world_model.hplus.jobs', return_value=jobs), patch(
                'or_harness.world_model.hplus.receipt_observation',
                side_effect=lambda h, job, **kwargs: observations[job['prediction_id']]):
            block = feedback(object(), task={'family': 'allocation'}, budget_chars=1, as_of=100)
        self.assertEqual(block['n_applicable'], 6)
        self.assertEqual(block['n_included'], 4)
        self.assertEqual([r['prediction_id'] for r in block['settled_examples']], ['p5', 'p4', 'p3', 'p2'])
        self.assertEqual(block['settled_examples'][0]['observation_basis'], observations['p5']['observation_basis'])

    def test_sufficient_single_and_joint_budgets_keep_all_selected_hplus_examples(self):
        for joint in (False, True):
            with self.subTest(joint=joint):
                block = self.hplus()
                r = request(0)
                r['prediction_context']['hplus_feedback'] = copy.deepcopy(block)
                if joint:
                    r['prediction_protocol'] = 'wm-so-joint/1'
                    r['candidates'] = [{'candidate_id': 'candidate_0', 'candidate': r.pop('candidate'),
                                        'prediction_context': {}}]
                size = enforce_full_request_budget(r, '')
                self.assertTrue(size['sendable'])
                self.assertEqual(r['prediction_context']['hplus_feedback'], block)
                row = size['material_delivery']['shared:hplus_feedback']
                self.assertEqual((row['selected_count'], row['delivered_count'], row['trimmed_count']), (4, 4, 0))
                self.assertEqual(row['row_field'], 'settled_examples')

    def test_hplus_pressure_removes_one_atomic_example_and_reports_counts(self):
        block = self.hplus(3)
        r = {'prediction_context': {'hplus_feedback': copy.deepcopy(block)}}
        initial = measure_request(r, '')['tokens']
        with patch.dict(os.environ, {'OR_HARNESS_INPUT_BUDGET_TOKENS': str(initial - 100)}):
            size = enforce_full_request_budget(r, '')
        self.assertTrue(size['sendable'])
        delivered = r['prediction_context']['hplus_feedback']
        self.assertEqual(delivered['settled_examples'], block['settled_examples'][:2])
        self.assertEqual(delivered['n_included'], 2)
        self.assertEqual(delivered['n_budget_trimmed'], 1)
        self.assertEqual(size['material_delivery']['shared:hplus_feedback']['trimmed_count'], 1)

    def test_knowledge_absence_miss_and_retrieval_fault_have_distinct_wm_visible_states(self):
        states = []
        for inventory, degraded in ((0, False), (7, False), (7, True), (None, False)):
            r = self.knowledge_request(inventory=inventory, degraded=degraded)
            size = enforce_full_request_budget(r, '')
            visible = r['prediction_context']['retrieval_evidence']['strategic_knowledge_availability']
            row = size['material_delivery']['shared:strategic_knowledge']
            self.assertEqual(visible['state'], row['state'])
            self.assertEqual(visible['delivered_count'], 0)
            states.append(visible['state'])
        self.assertEqual(states, ['knowledge_absent_in_frozen_baseline', 'no_relevant_retrieval',
                                  'retrieval_degraded', 'no_relevant_retrieval'])

    def test_knowledge_only_trimming_is_visible_when_execution_hits_remain(self):
        r = self.knowledge_request(hits=1, inventory=8)
        block = r['prediction_context']['retrieval_evidence']
        block['hits'].insert(0, {'layer': 'execution_evidence', 'identity': 'execution_evidence:ex',
                                 'evidence_id': 'ex', 'content': {'text': 'useful execution'}})
        block['n_hits'] = 2
        block['hits'][-1]['content']['body'] = 'knowledge work ' * 1000
        # Only retrieval material is present, so this exercises the last
        # strategic hit while a different retrieval layer remains populated.
        for key in ('g_candidate_evidence', 'cost_evidence', 'implementation_r_evidence', 'prediction_execution_pairs'):
            r['prediction_context'].pop(key)
        initial = measure_request(r, '')['tokens']
        with patch.dict(os.environ, {'OR_HARNESS_INPUT_BUDGET_TOKENS': str(initial - 100)}):
            size = enforce_full_request_budget(r, '')
        self.assertTrue(size['sendable'])
        self.assertEqual(block['n_hits'], 1)
        self.assertEqual(block['semantic']['strategic_knowledge'], [])
        visible = block['strategic_knowledge_availability']
        self.assertEqual(visible['state'], 'budget_trimmed')
        self.assertEqual((visible['selected_count'], visible['delivered_count'], visible['trimmed_count']), (1, 0, 1))
        self.assertEqual(size['material_delivery']['shared:strategic_knowledge']['state'], 'budget_trimmed')

    def test_missing_semantic_run_is_unknown_rather_than_absent_knowledge(self):
        r = self.knowledge_request()
        block = r['prediction_context']['retrieval_evidence']
        block['channels_run'] = ['structural']
        block['semantic'] = {'status': 'absent'}
        enforce_full_request_budget(r, '')
        visible = block['strategic_knowledge_availability']
        self.assertEqual(visible['inventory_state'], 'unknown')
        self.assertEqual(visible['state'], 'retrieval_not_run')

    def test_empty_scoped_or_legacy_inventory_does_not_establish_global_absence(self):
        for scope in ('historical_scoped_view', None):
            r = self.knowledge_request(inventory=0)
            knowledge = r['prediction_context']['capability_version']['knowledge_content']
            if scope:
                knowledge['inventory_scope'] = scope
            else:
                knowledge.pop('inventory_scope')
            enforce_full_request_budget(r, '')
            visible = r['prediction_context']['retrieval_evidence']['strategic_knowledge_availability']
            self.assertEqual(visible['inventory_state'], 'unknown')
            self.assertEqual(visible['state'], 'no_relevant_retrieval')

    def test_api_records_inventory_scope_without_using_retrieval_as_inventory(self):
        from or_harness.api import ORHarness
        from or_harness.strategy.embedding_index import LocalHashEmbeddingBackend
        from or_harness.world_model.provider import NotConfiguredProvider
        from or_harness.world_model.contracts import CandidateRef
        from or_harness.world_model.strategy_prediction import build_strategy_outcome_request
        with tempfile.TemporaryDirectory() as home:
            harness = ORHarness(home, embedding=LocalHashEmbeddingBackend(),
                                world_model=NotConfiguredProvider())
            try:
                context = harness.build_prediction_context(
                    {'task_id': 'inventory', 'family': 'allocation', 'text': 'Allocate one unit.'},
                    'ep', persist=False)
                knowledge = context.capability_version['knowledge_content']
                self.assertEqual(knowledge['knowledge_entries'], 0)
                self.assertEqual(knowledge['inventory_scope'], 'frozen_bank')
                candidate = CandidateRef(action_type='execute_strategy', task_id='inventory',
                                         episode_id='ep', solver='python', method={'steps': ['allocate']})
                built = build_strategy_outcome_request(context, candidate)
                state = built['prediction_context']['retrieval_evidence']['strategic_knowledge_availability']
                self.assertEqual(state['inventory_state'], 'empty_frozen_baseline')
            finally:
                harness.close()

    def test_execution_layer_fault_does_not_become_a_strategic_layer_fault(self):
        r = self.knowledge_request(inventory=7)
        block = r['prediction_context']['retrieval_evidence']
        block['degraded'] = [{'part': 'retrieval.semantic.execution_evidence', 'reason': 'index missing'}]
        enforce_full_request_budget(r, '')
        self.assertEqual(block['strategic_knowledge_availability']['state'], 'no_relevant_retrieval')


class TestFullChatMeasurement(unittest.TestCase):
    def test_local_tokenizer_loading_never_downloads_or_runs_custom_code(self):
        tokenizer=object()
        with patch.dict(sys.modules,{'transformers':SimpleNamespace(AutoTokenizer=SimpleNamespace())}):
            with patch('transformers.AutoTokenizer.from_pretrained',create=True,return_value=tokenizer) as loader:
                with patch.dict(os.environ,{'OR_WM_TOKENIZER_PATH':'/local/qwen-tokenizer'}):
                    provider=HttpChatProvider('http://unused','Qwen3.8-27B','')
        self.assertIs(provider.tokenizer,tokenizer)
        loader.assert_called_once_with('/local/qwen-tokenizer',local_files_only=True,trust_remote_code=False)

    def test_unreadable_configured_tokenizer_is_an_explicit_configuration_error(self):
        with patch.dict(sys.modules,{'transformers':SimpleNamespace(AutoTokenizer=SimpleNamespace())}):
            with patch('transformers.AutoTokenizer.from_pretrained',create=True,side_effect=OSError('missing')):
                with patch.dict(os.environ,{'OR_WM_TOKENIZER_PATH':'/missing'}):
                    with self.assertRaisesRegex(ValueError,'OR_WM_TOKENIZER_PATH'):
                        HttpChatProvider('http://unused','Qwen3.8-27B','')

    def test_actual_body_used_and_schema_accounted_separately(self):
        with patch.dict(os.environ, {'OR_WM_RESPONSE_FORMAT':'json_schema'}):
            p=HttpChatProvider('http://unused','Qwen3.8-27B','secret')
        r={'prediction_protocol':'wm-so-joint/1','candidates':[{
            'candidate_id':'candidate_0','candidate_digest':'digest',
            'candidate':{'scope':'attempt'},'prediction_context':{}}], 'prediction_context':{}}
        prepared=p.prepare_request(r)
        payload=p.budget_payload(prepared,'system')
        self.assertEqual(payload,p._chat_body(prepared,'system')[0])
        self.assertEqual(payload['response_format']['type'],'json_schema')
        measured=measure_request(prepared,'system',provider=p)
        object_provider=HttpChatProvider('http://unused','Qwen3.8-27B','')
        plain=copy.deepcopy(r)
        self.assertGreater(measured['tokens'],measure_request(plain,'system',provider=object_provider)['tokens'])
        self.assertGreater(measured['schema_chars'],0)
        self.assertNotIn('secret',json.dumps(payload))

    def test_configured_chat_tokenizer_has_priority_over_string_estimate(self):
        class Tokenizer:
            def apply_chat_template(self,messages,**kwargs):
                self.messages=messages;return [1]*77
            def encode(self,text,**kwargs):return [1]*11
        t=Tokenizer();p=HttpChatProvider('http://unused','Qwen3.8-27B','',tokenizer=t)
        r=request(1)
        size=measure_request(r,'system',provider=p)
        self.assertEqual(size['tokens'],77)
        self.assertEqual(size['basis'],'configured_chat_template')
        self.assertEqual(t.messages,p.budget_payload(r,'system')['messages'])
        self.assertFalse(size['server_usage_verified'])

    def test_fallback_measures_chat_envelope_not_only_context(self):
        r=request(1)
        size=measure_request(r,'system')
        self.assertTrue(size['is_estimate']);self.assertGreater(size['chars'],size['body_chars']+size['system_prompt_chars'])
        self.assertIn('template',size['measurement_scope'])

    def test_bad_configured_tokenizer_never_silently_becomes_an_estimate(self):
        class Broken:
            def apply_chat_template(self,*args,**kwargs):raise ValueError('wrong tokenizer')
        p=HttpChatProvider('http://unused','model','',tokenizer=Broken())
        with self.assertRaisesRegex(ValueError,'wrong tokenizer'):measure_request(request(1),'system',provider=p)

    def test_schema_allowance_is_not_reported_as_observed_usage(self):
        class Tokenizer:
            def apply_chat_template(self,*args,**kwargs):return [1]*50
            def encode(self,*args,**kwargs):return [1]*9
        with patch.dict(os.environ,{'OR_WM_RESPONSE_FORMAT':'json_schema'}):
            p=HttpChatProvider('http://unused','Qwen3.8-27B','',tokenizer=Tokenizer())
        r={'prediction_protocol':'wm-so-joint/1','candidates':[{'candidate_id':'c','candidate_digest':'d','candidate':{}}]}
        result=measure_request(r,'system',provider=p)
        self.assertEqual(result['tokens'],59)
        self.assertEqual(result['schema_allowance_tokens'],9)
        self.assertTrue(result['is_estimate']);self.assertFalse(result['server_usage_verified'])


class TestRProjection(unittest.TestCase):
    def row(self):
        return {'execution_id':'ex1','task_id':'t','status':'error','solver_interface':'python',
            'method':{'actual':{'name':'method','steps':['step'+str(i)for i in range(7)]}},
            'r_events':{'implementation_failure':{'label':1,'basis':'defect','observation_rule_version':'wm-r-implementation-window/2'},
                        'timeout':{'label':1,'basis':'timeout','observation_rule_version':'wm-r-implementation-window/2'}},
            'implementation_evidence':{'label':1,'reason':'defect','scope':'candidate','observation_rule_version':'v',
                'start':100,'end':200,'prediction_id':'P','complete':False,
                'timeout':{'label':1,'basis':'timeout','wall_budget_s':1200},
                'facts':[{'occurred_at':123,'classification':'implementation','phase':'code','summary':'TypeError',
                          'detail_refs':['orx inspect something'],'corrections':[{'started_at':150,'method':'fix API','result':'success'}]}]},
            'formal_technical_outcome':{'label':0,'observation_rule_version':'formal/v1'}}

    def test_audit_only_removed_facts_repairs_and_formal_diagnostic_preserved(self):
        row=self.row();before=copy.deepcopy(row)
        case=_r_case(row,similarity={'overall':1},relevance='same_solver_interface')
        self.assertEqual(row,before)
        self.assertEqual(case['formal_technical_outcome'],row['formal_technical_outcome'])
        self.assertEqual(case['events']['implementation_failure']['label'],1)
        self.assertEqual(case['implementation_evidence']['timeout']['wall_budget_s'],1200)
        self.assertEqual(case['implementation_evidence']['timeout']['event_ref'],'events.timeout')
        self.assertEqual(case['implementation_evidence']['facts'][0]['corrections'],[{'method':'fix API','result':'success'}])
        self.assertNotIn('orx inspect',json.dumps(case));self.assertNotIn('occurred_at',json.dumps(case))
        self.assertEqual(len(case['work']['steps']),7)

    def test_unequal_timeout_facts_are_not_merged(self):
        row=self.row();row['implementation_evidence']['timeout']['label']=0
        case=_r_case(row,similarity={},relevance='same_solver_interface')
        self.assertEqual(case['events']['timeout']['label'],1)
        self.assertEqual(case['implementation_evidence']['timeout']['label'],0)

    def test_constants_only_factored_when_every_case_explicitly_agrees(self):
        a=_r_case(self.row(),similarity={},relevance='same_solver_interface');b=copy.deepcopy(a)
        b['formal_technical_outcome']['observation_rule_version']='different/v2'
        block={'cases':[a,b]};_r_case_defaults(block)
        self.assertEqual(block['case_defaults']['implementation_evidence']['scope'],'candidate')
        self.assertIn('observation_rule_version',a['formal_technical_outcome'])
        self.assertIn('observation_rule_version',b['formal_technical_outcome'])
