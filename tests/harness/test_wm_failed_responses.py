"""Host-only failed final answers: mocked HTTP, isolated stores, atomic files."""
import contextlib
import errno
import io
import json
import multiprocessing
import os
from pathlib import Path
import stat
import tempfile
import unittest
import urllib.error
from unittest.mock import patch

from helpers import HarnessTestCase
from test_build73_joint import content
from or_harness.api import ORHarness
from or_harness.world_model import failed_responses
from or_harness.world_model.provider import HttpChatProvider, _take_final_answer


RAW = 'FINAL_ANSWER_PRIVATE_SENTINEL'
THOUGHT = 'RAW_REASONING_PRIVATE_SENTINEL'
KEY = 'API_KEY_PRIVATE_SENTINEL'
OUTER = 'HTTP_ENVELOPE_PRIVATE_SENTINEL'
INPUT = 'FULL_INPUT_PRIVATE_SENTINEL'
USAGE = {'prompt_tokens': 100, 'completion_tokens': 50,
         'completion_tokens_details': {'reasoning_tokens': 7}}


def complete_answer(request):
    return json.dumps({'predictions': [
        {'candidate_id': row['candidate_id'], 'candidate_digest': row['candidate_digest'],
         **content(row['benefit_convention'])} for row in request['candidates']]})


class ScriptedHttp(HttpChatProvider):
    def __init__(self):
        super().__init__('https://wm.invalid/v1', 'Qwen3.8-27B', KEY)
        self.answer = complete_answer
        self.finish_reason = 'stop'
        self.network_error = None
        self.results = []
        self.wire = []

    def response(self, http_request, timeout=None):
        if self.network_error is not None:
            raise self.network_error
        body = json.loads(http_request.data)
        self.wire.append(body)
        request = json.loads(body['messages'][1]['content'])
        envelope = {'choices': [{'message': {'content': self.answer(request),
            'reasoning_content': THOUGHT}, 'finish_reason': self.finish_reason}],
            'usage': USAGE, 'outer_private_data': OUTER, 'Authorization': KEY}
        return io.BytesIO(json.dumps(envelope).encode())

    def predict(self, request, timeout_s=None):
        with patch('urllib.request.urlopen', side_effect=self.response):
            result = super().predict(request, timeout_s=timeout_s)
        self.results.append(result)
        return result


class TestFailedResponseCapture(HarnessTestCase):
    def setUp(self):
        super().setUp()
        host = tempfile.TemporaryDirectory()
        self.addCleanup(host.cleanup)
        self.directory = Path(host.name) / 'host-only-responses'
        env = patch.dict(os.environ, {'OR_WM_DUMP_FAILED_RESPONSE': '1',
            'OR_WM_FAILED_RESPONSE_DIR': str(self.directory), 'OR_WM_ENABLE_THINKING': '',
            'OR_WM_THINKING_TOKEN_BUDGET': '', 'OR_HARNESS_WM_PREDICTION_MODE': 'joint',
            'OR_HARNESS_WM_INDEPENDENT_FALLBACK': '0', 'OR_EMBEDDING_BACKEND': 'none'})
        env.start()
        self.addCleanup(env.stop)
        self.provider = ScriptedHttp()
        self.h = ORHarness(self.home, world_model=self.provider)
        self.addCleanup(self.h.close)
        self.task = {'task_id': 'failed-response', 'family': 'allocation', 'text': INPUT}
        self.candidates = [{'solver': name, 'method': {'name': 'allocation', 'steps': ['model', 'verify']}}
                           for name in ('highs', 'pulp', 'ortools')]

    def plan(self):
        plan = self.h.plan_next(self.task, 'E', candidates=self.candidates, limits={'max_model_calls': 1})
        predictions = [self.h.get_strategy_outcome_prediction(row['prediction_id']) for row in plan['candidates']]
        return plan, predictions

    def files(self):
        return list(self.directory.glob('*.json'))

    def assert_failed(self, plan, predictions, kind):
        self.assertIsNone(plan['selected_prediction_id'])
        self.assertEqual(plan['model_calls_made'], 1)
        self.assertTrue(all(p.status == 'invalid' for p in predictions))
        self.assertTrue(all(p.trace.model_info['failure']['kind'] == kind for p in predictions))
        self.assertEqual(sum(p.trace.call_cost is not None for p in predictions), 1)
        self.assertEqual(sum('call_usage' in p.trace.model_info for p in predictions), 1)
        self.assertEqual(plan['planning_cost']['cost']['llm_tokens'], 150)
        self.assertEqual(len({p.trace.model_info['wm_call_id'] for p in predictions}), 1)

    def assert_no_record_leak(self, plan, predictions, answer):
        later = self.h.build_prediction_context(
            {'task_id': 'later', 'family': 'allocation', 'text': 'Later synthetic task.'}, 'NEXT')
        serialized = [json.dumps(plan), json.dumps([p.to_dict() for p in predictions]),
                      '\n'.join(self.h.store.conn.iterdump()), json.dumps(later.provider_view())]
        for text in serialized:
            for private in (answer, THOUGHT, KEY, OUTER):
                self.assertNotIn(private, text)
        for path in Path(self.home).rglob('*'):
            if path.is_file():
                for private in (answer, THOUGHT, KEY, OUTER):
                    self.assertNotIn(private.encode(), path.read_bytes())
        for result in self.provider.results:
            self.assertIsNone(getattr(result, '_final_answer_text', None))
            self.assertNotIn('_final_answer_text', result)

    def test_default_off_has_no_raw_transport_or_file(self):
        os.environ.pop('OR_WM_DUMP_FAILED_RESPONSE')
        self.provider.answer = lambda request: RAW
        plan, predictions = self.plan()
        self.assert_failed(plan, predictions, 'unparsable')
        self.assertFalse(self.directory.exists())
        self.assertFalse(hasattr(self.provider.results[0], '_final_answer_text'))
        self.assert_no_record_leak(plan, predictions, RAW)

    def test_structure_failure_writes_one_file_with_receipt_and_expected_identity(self):
        answers = []
        def missing(request):
            value = json.loads(complete_answer(request))
            value['predictions'].pop()
            answer = json.dumps(value, indent=3)
            answers.append(answer)
            return answer
        self.provider.answer = missing
        plan, predictions = self.plan()
        self.assert_failed(plan, predictions, 'joint_response_invalid')
        self.assertEqual(len(self.files()), 1)
        record = json.loads(self.files()[0].read_text())
        call_id = predictions[0].trace.model_info['wm_call_id']
        self.assertEqual(self.files()[0].name, call_id + '.json')
        self.assertEqual(record['wm_call_id'], call_id)
        self.assertEqual(record['task_id'], self.task['task_id'])
        self.assertEqual(record['episode_id'], 'E')
        self.assertEqual(record['prediction_mode'], 'joint')
        self.assertEqual(record['candidate_count'], 3)
        self.assertEqual(record['final_answer_text'], answers[0])
        self.assertEqual(record['expected_candidates'], [
            {key: p.trace.model_info[key] for key in ('candidate_id', 'candidate_digest')} for p in predictions])
        self.assertEqual(record['failure']['missing_candidate_ids'], ['candidate_2'])
        self.assertEqual(record['finish_reason'], 'stop')
        self.assertEqual(record['usage']['completion_tokens'], 50)
        self.assertEqual(record['usage']['reasoning_tokens'], 7)
        self.assertEqual(record['usage']['llm_tokens'], 150)
        self.assertEqual(record['latency_s'], self.provider.results[0]['latency_s'])
        for private in (THOUGHT, KEY, OUTER, INPUT):
            self.assertNotIn(private, self.files()[0].read_text())
        self.assertEqual(stat.S_IMODE(self.directory.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(self.files()[0].stat().st_mode), 0o600)
        self.assertEqual(list(self.directory.iterdir()), self.files())
        self.assert_no_record_leak(plan, predictions, answers[0])

    def test_invalid_final_json_is_saved_but_not_put_in_prediction_or_future_material(self):
        self.provider.answer = lambda request: RAW
        plan, predictions = self.plan()
        self.assert_failed(plan, predictions, 'unparsable')
        self.assertEqual(json.loads(self.files()[0].read_text())['final_answer_text'], RAW)
        self.assert_no_record_leak(plan, predictions, RAW)

    def test_truncated_partial_final_answer_is_saved_with_length_reason(self):
        partial = '{"predictions":[{"candidate_id":"' + RAW
        self.provider.answer = lambda request: partial
        self.provider.finish_reason = 'length'
        plan, predictions = self.plan()
        self.assert_failed(plan, predictions, 'truncated')
        record = json.loads(self.files()[0].read_text())
        self.assertEqual(record['final_answer_text'], partial)
        self.assertEqual(record['finish_reason'], 'length')
        self.assert_no_record_leak(plan, predictions, partial)

    def test_success_never_writes_a_diagnostic_file(self):
        plan, predictions = self.plan()
        self.assertIsNotNone(plan['selected_prediction_id'])
        self.assertTrue(all(p.status == 'valid' for p in predictions))
        self.assertFalse(self.directory.exists())
        self.assertTrue(all(getattr(result, '_final_answer_text', None) is None for result in self.provider.results))

    def test_network_failure_without_an_answer_never_fabricates_a_file(self):
        self.provider.network_error = urllib.error.URLError('connection reset by peer')
        plan, predictions = self.plan()
        self.assertIsNone(plan['selected_prediction_id'])
        self.assertTrue(all(p.trace.model_info['failure']['kind'] == 'network_error' for p in predictions))
        self.assertFalse(self.directory.exists())
        self.assertTrue(all('failed_response_dump_error' not in p.trace.model_info for p in predictions))

    def test_timeout_without_final_content_never_fabricates_a_file(self):
        self.provider.network_error = TimeoutError('timed out')
        _, predictions = self.plan()
        self.assertTrue(all(p.trace.model_info['failure']['kind'] == 'timeout' for p in predictions))
        self.assertFalse(self.directory.exists())

    def test_null_empty_and_whitespace_answers_are_not_saved(self):
        for answer in (None, '', '  '):
            with self.subTest(answer=answer):
                self.provider.answer = lambda request: answer
                plan, _ = self.plan()
                self.assertIsNone(plan['selected_prediction_id'])
                self.assertFalse(self.directory.exists())

    def test_link_failure_preserves_original_failure_usage_and_cleans_temporary_file(self):
        self.provider.answer = lambda request: RAW
        with patch.object(failed_responses.os, 'link', side_effect=OSError(errno.ENOSPC, 'no space')):
            plan, predictions = self.plan()
        self.assert_failed(plan, predictions, 'unparsable')
        self.assertEqual(predictions[0].trace.model_info['failed_response_dump_error'],
                         {'error_type': 'OSError', 'errno': errno.ENOSPC})
        self.assertTrue(all('failed_response_dump_error' not in p.trace.model_info for p in predictions[1:]))
        self.assertEqual(list(self.directory.iterdir()), [])
        self.assert_no_record_leak(plan, predictions, RAW)

    def test_missing_host_directory_does_not_fall_back_to_the_memory_home(self):
        os.environ.pop('OR_WM_FAILED_RESPONSE_DIR')
        self.provider.answer = lambda request: RAW
        plan, predictions = self.plan()
        self.assert_failed(plan, predictions, 'unparsable')
        error = predictions[0].trace.model_info['failed_response_dump_error']
        self.assertEqual(error['error_type'], 'ValueError')
        self.assertIn('OR_WM_FAILED_RESPONSE_DIR', error['detail'])
        self.assertFalse((Path(self.home) / 'diagnostics').exists())
        self.assert_no_record_leak(plan, predictions, RAW)

    def test_relative_or_memory_home_directory_is_rejected(self):
        for directory in ('relative-dumps', self.home, str(Path(self.home) / 'diagnostics')):
            with self.subTest(directory=directory):
                os.environ['OR_WM_FAILED_RESPONSE_DIR'] = directory
                self.provider.answer = lambda request: RAW
                plan, predictions = self.plan()
                self.assert_failed(plan, predictions, 'unparsable')
                self.assertEqual(predictions[0].trace.model_info['failed_response_dump_error']['error_type'], 'ValueError')
                self.assertFalse(self.directory.exists())

    def test_existing_public_directory_is_rejected_without_changing_its_permissions(self):
        self.directory.mkdir(mode=0o755)
        self.directory.chmod(0o755)
        self.provider.answer = lambda request: RAW
        plan, predictions = self.plan()
        self.assert_failed(plan, predictions, 'unparsable')
        self.assertEqual(predictions[0].trace.model_info['failed_response_dump_error']['error_type'], 'PermissionError')
        self.assertEqual(stat.S_IMODE(self.directory.stat().st_mode), 0o755)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_symlink_back_into_memory_home_is_rejected(self):
        self.directory.symlink_to(Path(self.home) / 'diagnostics')
        self.provider.answer = lambda request: RAW
        plan, predictions = self.plan()
        self.assert_failed(plan, predictions, 'unparsable')
        self.assertEqual(predictions[0].trace.model_info['failed_response_dump_error']['error_type'], 'ValueError')
        self.assertFalse((Path(self.home) / 'diagnostics').exists())

    def test_cli_output_contains_neither_final_answer_reasoning_nor_credentials(self):
        from or_harness.cli import main
        self.provider.answer = lambda request: RAW
        out = io.StringIO()
        with patch('urllib.request.urlopen', side_effect=self.provider.response), \
                patch.dict(os.environ, {'OR_WM_API_KEY': KEY}), contextlib.redirect_stdout(out):
            code = main(['--home', str(Path(self.home) / 'cli-home'),
                '--world-model', 'https://wm.invalid/v1::Qwen3.8-27B', 'plan-next',
                '--task', json.dumps(self.task), '--episode', 'CLI', '--candidates', json.dumps(self.candidates)])
        self.assertEqual(code, 0)
        self.assertIsNone(json.loads(out.getvalue())['result']['selected_prediction_id'])
        self.assertEqual(len(self.files()), 1)
        for private in (RAW, THOUGHT, KEY, OUTER):
            self.assertNotIn(private, out.getvalue())

    def test_single_candidate_protocol_result_remains_unchanged_when_capture_is_on(self):
        self.provider.answer = lambda request: RAW
        result = self.provider.predict({'prediction_protocol': 'wm-so/1'})
        self.assertIs(type(result), dict)
        self.assertIsNone(_take_final_answer(result))
        self.assertFalse(self.directory.exists())

    def test_private_transport_attribute_is_not_a_serializable_result_field(self):
        self.provider.answer = lambda request: RAW
        result = self.provider.predict({'prediction_protocol': 'wm-so-joint/1'})
        self.assertNotIn(RAW, json.dumps(result))
        self.assertNotIn('_final_answer_text', result)
        self.assertEqual(_take_final_answer(result), RAW)
        self.assertIsNone(_take_final_answer(result))

    def test_capture_switch_does_not_change_http_request_parameters_or_usage(self):
        self.provider.answer = lambda request: RAW
        os.environ['OR_WM_DUMP_FAILED_RESPONSE'] = '0'
        off = self.provider.predict({'prediction_protocol': 'wm-so-joint/1'})
        os.environ['OR_WM_DUMP_FAILED_RESPONSE'] = '1'
        on = self.provider.predict({'prediction_protocol': 'wm-so-joint/1'})
        self.assertEqual(self.provider.wire[0], self.provider.wire[1])
        self.assertEqual(off['usage'], on['usage'])
        self.assertEqual(off['diagnostics'], on['diagnostics'])
        _take_final_answer(on)


def _dump_worker(home, directory, call_id, barrier, connection):
    original_link = failed_responses.os.link
    def publish(source, target):
        barrier.wait(timeout=20)
        return original_link(source, target)
    try:
        with patch.dict(os.environ, {'OR_WM_FAILED_RESPONSE_DIR': directory}), \
                patch.object(failed_responses.os, 'link', side_effect=publish):
            failed_responses.dump_failed_response(home, call_id=call_id,
                candidates=[{'candidate_id': 'candidate_0', 'candidate_digest': 'digest',
                             'candidate': {'task_id': 't', 'episode_id': 'E'}}],
                failure={'kind': 'joint_response_invalid', 'detail': 'synthetic failure'},
                receipt={'usage': USAGE, 'latency_s': .1, 'diagnostics': {'finish_reason': 'stop'}},
                final_answer=call_id + ': final answer')
        connection.send(('ok', call_id))
    except Exception as exc:
        connection.send(('error', type(exc).__name__, str(exc)))
    finally:
        connection.close()


class TestConcurrentFailedResponseFiles(unittest.TestCase):
    def test_existing_call_file_is_never_overwritten_and_temporary_is_cleaned(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / 'host-only'
            arguments = {'call_id': 'wm_call_unique', 'candidates': [{'candidate_id': 'candidate_0',
                'candidate_digest': 'digest', 'candidate': {'task_id': 't', 'episode_id': 'E'}}],
                'failure': {'kind': 'joint_response_invalid', 'detail': 'fixture'}, 'receipt': {}}
            with patch.dict(os.environ, {'OR_WM_FAILED_RESPONSE_DIR': str(directory)}):
                failed_responses.dump_failed_response(Path(root) / 'memory', **arguments, final_answer='first')
                saved = (directory / 'wm_call_unique.json').read_bytes()
                with self.assertRaises(FileExistsError):
                    failed_responses.dump_failed_response(Path(root) / 'memory', **arguments, final_answer='second')
            self.assertEqual((directory / 'wm_call_unique.json').read_bytes(), saved)
            self.assertEqual([p.name for p in directory.iterdir()], ['wm_call_unique.json'])

    def test_two_processes_publish_distinct_call_files_without_overwriting(self):
        with tempfile.TemporaryDirectory() as root:
            directory = str(Path(root) / 'host-only')
            home = str(Path(root) / 'memory')
            ctx = multiprocessing.get_context('spawn')
            barrier = ctx.Barrier(2)
            processes, receivers = [], []
            try:
                for i in range(2):
                    receiver, sender = ctx.Pipe(duplex=False)
                    process = ctx.Process(target=_dump_worker,
                        args=(home, directory, 'wm_call_' + str(i), barrier, sender))
                    process.start()
                    sender.close()
                    processes.append(process)
                    receivers.append(receiver)
                for receiver in receivers:
                    self.assertTrue(receiver.poll(20), 'diagnostic worker did not return')
                    self.assertEqual(receiver.recv()[0], 'ok')
                for process in processes:
                    process.join(timeout=5)
                    self.assertEqual(process.exitcode, 0)
                files = list(Path(directory).iterdir())
                self.assertEqual({p.name for p in files}, {'wm_call_0.json', 'wm_call_1.json'})
                for path in files:
                    record = json.loads(path.read_text())
                    self.assertEqual(record['final_answer_text'], path.stem + ': final answer')
                    self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            finally:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                    process.join(timeout=5)
                    process.close()
                for receiver in receivers:
                    receiver.close()


if __name__ == '__main__':
    unittest.main()
