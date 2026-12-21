"""Standalone synthetic checks: no project question/result files or API calls.

Run this file directly to avoid loading other suites or conftest hooks.
"""
import sys
import ast
import types
from copy import deepcopy
from time import perf_counter
from pathlib import Path
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import robust_pipeline as rag
import final_pipeline


QUESTION = 'Where is the prize recipient based?'
CONFIG = {'generation': {'model_name': rag.MODEL, 'temperature': 0.7}}


class Index:
    def __init__(self, empty=False, chunks=True):
        self.seed = {'chunk_id': 'award', 'title': 'Award register',
                     'text': 'The prize recipient Ada Vale is based in Birch.'}
        self.other = {'chunk_id': 'person', 'title': 'Ada Vale', 'text': 'Ada Vale lives in Birch.'}
        self.articles = [self.seed, self.other]
        self.chunks = [self.seed, self.other] if chunks else []
        self.empty = empty
        self.retrievals = []

    def retrieve(self, question):
        self.retrievals.append(question)
        return ([] if self.empty else [self.seed]), []


def scripted(responses):
    values, calls = iter(responses), []
    def generate(prompt, timeout):
        calls.append((prompt, timeout))
        result = next(values)
        if isinstance(result, BaseException):
            raise result
        return result
    return generate, calls


def run(responses, *, index=None, assess=None, **kwargs):
    generate, calls = scripted(responses)
    result = rag.answer_robust_question(QUESTION, CONFIG, index or Index(),
        generate_fn=generate, assess_fn=assess or (lambda *args: {'support': .8, 'contradiction': .01}),
        rank_fn=lambda q, rows: rows, **kwargs)
    return result, calls


class CitationTests(unittest.TestCase):
    def setUp(self):
        self.contexts = [{'id': 'E0'}, {'id': 'E1'}]

    def test_plain_answer_with_multiple_citations_preserves_all_parts(self):
        result = rag.parse_answer('Aster requires a permit [1]; visitors must arrive before dusk [2].', self.contexts)
        self.assertEqual(result['answer'], 'Aster requires a permit; visitors must arrive before dusk.')
        self.assertEqual(result['ids'], ('E0', 'E1'))

    def test_combined_citation_and_numeric_value(self):
        result = rag.parse_answer('Answer: 42 participants [1, 2]', self.contexts)
        self.assertEqual(result['answer'], '42 participants')
        self.assertEqual(result['ids'], ('E0', 'E1'))

    def test_explicit_abstention_with_optional_citation(self):
        for text in ('unanswerable', 'Unanswerable.', 'unanswerable [1]'):
            with self.subTest(text=text):
                self.assertIsNone(rag.parse_answer(text, self.contexts))

    def test_missing_or_unseen_citations_are_errors(self):
        for text in ('Birch', 'Birch [9]', None):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    rag.parse_answer(text, self.contexts)


class PreservationTests(unittest.TestCase):
    def test_budget_expiry_preserves_last_answer(self):
        now = [0.0]
        def generate(prompt, timeout):
            now[0] = 60.0
            return 'Birch [1]'
        answers, _, trace = rag.answer_robust_question(QUESTION, CONFIG, Index(),
            generate_fn=generate, assess_fn=lambda *args: {}, rank_fn=lambda q, rows: rows,
            clock=lambda: now[0])
        self.assertEqual(answers[0]['answer_candidate'], 'Birch')
        self.assertEqual(trace['stop_reason'], 'budget_preserved_best')
        self.assertEqual(trace['generation_calls'], 1)

    def test_later_abstention_cannot_erase_existing_answer(self):
        (answers, _, trace), calls = run(['Birch [1]', 'unanswerable'])
        self.assertEqual(answers, [{'answer_candidate': 'Birch', 'sources': ['Award register']}])
        self.assertEqual(len(calls), 2)
        self.assertTrue(trace['preserved_candidate'])

    def test_later_timeout_preserves_answer_and_records_failure(self):
        (answers, _, trace), _ = run(['Birch [1]', TimeoutError('simulated outage')])
        self.assertEqual(answers[0]['answer_candidate'], 'Birch')
        self.assertEqual(trace['operational_errors'][0]['type'], 'TimeoutError')

    def test_later_malformed_response_preserves_answer(self):
        (answers, _, trace), _ = run(['Birch [1]', 'unattributed text', 'still missing citations'])
        self.assertEqual(answers[0]['answer_candidate'], 'Birch')
        self.assertTrue(any(e['status'] == 'invalid_citations' for e in trace['candidate_events']))

    def test_low_entailment_is_not_an_abstention_veto(self):
        (answers, _, _), _ = run(['Birch [1]'], use_multihop=False,
            assess=lambda *args: {'support': .01, 'contradiction': .1})
        self.assertEqual(answers[0]['answer_candidate'], 'Birch')

    def test_assessment_failure_is_soft(self):
        def unavailable(*args):
            raise RuntimeError('simulated classifier outage')
        (answers, _, trace), _ = run(['Birch [1]'], use_multihop=False, assess=unavailable)
        self.assertEqual(answers[0]['answer_candidate'], 'Birch')
        self.assertEqual(trace['operational_errors'][0]['stage'], 'optional_assessment')

    def test_no_valid_model_response_is_an_error_not_unanswerable(self):
        for responses in ([TimeoutError('offline')], ['no citation', 'still no citation']):
            with self.subTest(responses=responses):
                with self.assertRaisesRegex(RuntimeError, 'no valid model answer'):
                    run(responses, use_multihop=False)

    def test_genuine_abstention_remains_supported(self):
        (answers, _, trace), _ = run(['unanswerable'], use_multihop=False)
        self.assertEqual(answers, [{'answer_candidate': 'unanswerable', 'sources': []}])
        self.assertFalse(trace['preserved_candidate'])

    def test_clear_contradiction_can_reject_a_candidate(self):
        (answers, _, trace), _ = run(['Birch [1]'], use_multihop=False,
            assess=lambda *args: {'support': .001, 'contradiction': .999})
        self.assertEqual(answers[0]['answer_candidate'], 'unanswerable')
        self.assertEqual(trace['candidate_events'][-1]['status'], 'explicit_contradiction')

    def test_abstention_ablation_disables_only_posthoc_contradiction_gate(self):
        (answers, _, _), _ = run(['Birch [1]'], use_multihop=False, use_abstain=False,
            assess=lambda *args: {'support': .001, 'contradiction': .999})
        self.assertEqual(answers[0]['answer_candidate'], 'Birch')

    def test_better_candidate_can_replace_a_weaker_one(self):
        scores = iter([.1, .9])
        (answers, _, _), _ = run(['The recipient lives in Birch [1]', 'Birch [2]'],
            assess=lambda *args: {'support': next(scores), 'contradiction': 0})
        self.assertEqual(answers[0]['answer_candidate'], 'Birch')
        self.assertEqual(set(answers[0]['sources']), {'Ada Vale', 'Award register'})


class RetrievalTests(unittest.TestCase):
    def test_short_complete_names_are_not_excluded_by_alias_length(self):
        links = rag.ArticleLinks([{'title': 'Li Yu', 'text': 'A biography.'}])
        evidence = [{'id': 'E0', 'title': 'Register', 'text': 'Li Yu received the award.'}]
        anchors = links.discover(QUESTION, evidence, set())
        self.assertEqual([a['title'] for a in anchors], ['Li Yu'])

    def test_reranking_work_is_bounded_for_large_articles(self):
        index = Index()
        index.chunks.extend({'title': 'Ada Vale', 'text': f'Note {i} about Ada Vale.', 'chunk_id': str(i)}
                            for i in range(100))
        sizes = []
        def rank(q, rows):
            sizes.append(len(rows)); return rows
        generate, _ = scripted(['Birch [1]', 'unanswerable'])
        rag.answer_robust_question(QUESTION, CONFIG, index, generate_fn=generate,
                                  assess_fn=lambda *args: {}, rank_fn=rank)
        self.assertTrue(sizes)
        self.assertLessEqual(max(sizes), 16)

    def test_two_hops_without_model_planning(self):
        index = Index()
        index.seed['text'] = 'The prize recipient is Ada Vale.'
        index.other['text'] = 'Ada Vale works at Cedar Institute.'
        third = {'chunk_id': 'lab', 'title': 'Cedar Institute', 'text': 'Cedar Institute is located in Birch.'}
        index.articles.append(third); index.chunks.append(third)
        (answers, _, trace), calls = run(['unanswerable', 'unanswerable', 'Birch [3]'], index=index)
        self.assertEqual(answers[0]['answer_candidate'], 'Birch')
        self.assertEqual(set(answers[0]['sources']), {'Award register', 'Ada Vale', 'Cedar Institute'})
        self.assertEqual(len(calls), 3)
        self.assertEqual([e['title'] for e in trace['expansions']], ['Ada Vale', 'Cedar Institute'])
        self.assertTrue(all('S0 |' not in prompt and 'YES or NO' not in prompt for prompt, _ in calls))

    def test_retrieval_stagnation_stops_without_spinning(self):
        (answers, _, trace), calls = run(['unanswerable'], index=Index(chunks=False))
        self.assertEqual(len(calls), 1)
        self.assertEqual(trace['stop_reason'], 'retrieval_stagnated')

    def test_expansion_error_cannot_erase_a_candidate(self):
        generate, _ = scripted(['Birch [1]'])
        def broken(*args):
            raise RuntimeError('ranker unavailable')
        answers, _, trace = rag.answer_robust_question(QUESTION, CONFIG, Index(), generate_fn=generate,
            assess_fn=lambda *args: {}, rank_fn=broken)
        self.assertEqual(answers[0]['answer_candidate'], 'Birch')
        self.assertEqual(trace['stop_reason'], 'expansion_error_preserved_best')

    def test_unseen_entity_names_cannot_be_fabricated_by_link_expansion(self):
        index = Index(); evidence = rag.Evidence(rag.Policy()); evidence.add([index.seed])
        anchors = rag.ArticleLinks(index.articles).discover(QUESTION, evidence.view(), set())
        self.assertEqual({a['title'] for a in anchors}, {'Ada Vale'})
        self.assertTrue(all(a['alias'] in index.seed['text'] for a in anchors))

    def test_ambiguous_single_word_alias_is_not_followed(self):
        articles = [{'title': 'Morgan Ashford', 'text': ''}, {'title': 'Taylor Ashford', 'text': ''}]
        links = rag.ArticleLinks(articles)
        evidence = [{'id': 'E0', 'title': 'Register', 'text': 'Ashford received the prize.'}]
        self.assertEqual(links.discover(QUESTION, evidence, set()), [])

    def test_empty_retrieval_uses_no_model_call(self):
        (answers, _, trace), calls = run([], index=Index(empty=True))
        self.assertEqual(calls, [])
        self.assertEqual(answers[0]['answer_candidate'], 'unanswerable')
        self.assertEqual(trace['stop_reason'], 'no_evidence')

    def test_word_limits_and_protected_premise(self):
        policy = rag.Policy(working_words=8, observed_words=20)
        evidence = rag.Evidence(policy)
        evidence.add([{'title': 'Premise', 'text': 'one two three four'}])
        evidence.protected.add('E0')
        evidence.add([{'title': 'Other', 'text': 'five six seven eight'}])
        evidence.add([{'title': 'New', 'text': 'nine ten eleven twelve'}], parents=['E0'])
        self.assertIn('E0', evidence.active)
        self.assertNotIn('E1', evidence.active)
        self.assertLessEqual(evidence.working_words, 8)
        self.assertLessEqual(evidence.observed_words, 20)

    def test_unknown_titles_are_not_published(self):
        (answers, _, _), _ = run(['Birch [1]'], use_multihop=False, valid_titles={'Another corpus'})
        self.assertEqual(answers[0]['answer_candidate'], 'unanswerable')

    def test_generation_call_cap_includes_format_retry(self):
        (answers, _, trace), calls = run(['bad format', 'Birch [1]'], policy=rag.Policy(max_calls=2))
        self.assertEqual(answers[0]['answer_candidate'], 'Birch')
        self.assertEqual(len(calls), 2)
        self.assertEqual(trace['generation_calls'], 2)


class IntegrationTests(unittest.TestCase):
    def test_default_engine_never_calls_legacy_repairs_or_loads_run_configs(self):
        expected = ([{'answer_candidate': 'Birch', 'sources': ['Register']}], ['Register'], {'engine': 'robust'})
        with patch.object(final_pipeline, '_answer_legacy_question', side_effect=AssertionError('legacy called')), \
             patch('pathlib.Path.read_text', side_effect=AssertionError('file read')), \
             patch.object(rag, 'answer_robust_question', return_value=expected) as called:
            self.assertEqual(final_pipeline.answer_final_question(QUESTION, CONFIG, object()), expected)
            self.assertEqual(called.call_args.args[1]['generation']['temperature'], 0)
            self.assertEqual(CONFIG['generation']['temperature'], .7)

    def test_legacy_is_explicit_opt_in(self):
        cfg = {**CONFIG, 'final_engine': 'legacy'}
        with patch.object(final_pipeline, '_answer_legacy_question', return_value=('legacy',)) as called:
            self.assertEqual(final_pipeline.answer_final_question(QUESTION, cfg, object()), ('legacy',))
            called.assert_called_once()

    def test_fresh_inference_opens_no_files(self):
        with patch('builtins.open', side_effect=AssertionError('file opened')), \
             patch('pathlib.Path.read_text', side_effect=AssertionError('file read')):
            (answers, _, _), _ = run(['Birch [1]'], use_multihop=False)
        self.assertEqual(answers[0]['answer_candidate'], 'Birch')

    def test_invalid_runtime_engine_is_not_silently_accepted(self):
        with self.assertRaises(ValueError):
            final_pipeline.resolve_final_config({**CONFIG, 'final_engine': 'unknown'})

    def test_optional_model_is_warmed_before_queries(self):
        loaded = []
        fake = types.SimpleNamespace(get_nli_model=lambda name: loaded.append(name))
        cfg = {}
        with patch.dict(sys.modules, {'context_rerank': fake}):
            self.assertTrue(rag.warm_robust_models(cfg))
        self.assertTrue(cfg['robust_runtime']['nli_ready'])
        self.assertEqual(len(loaded), 1)

    def test_unavailable_optional_model_does_not_block_answers(self):
        def unavailable(name):
            raise OSError('simulated missing weights')
        cfg = {}
        with patch.dict(sys.modules, {'context_rerank': types.SimpleNamespace(get_nli_model=unavailable)}):
            self.assertFalse(rag.warm_robust_models(cfg))
        generate, _ = scripted(['Birch [1]'])
        with patch.object(rag, 'default_assess', side_effect=AssertionError('cold model retried')):
            answers, _, _ = rag.answer_robust_question(QUESTION, cfg, Index(), use_multihop=False,
                generate_fn=generate, rank_fn=lambda q, rows: rows)
        self.assertEqual(answers[0]['answer_candidate'], 'Birch')


class EndpointTests(unittest.TestCase):
    def endpoint(self, answer_fn):
        # Compile only the handler: no app startup, corpus, UI samples, other
        # test modules or external services are loaded.
        tree = ast.parse((Path(__file__).resolve().parents[1] / 'app.py').read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'answer')
        node.decorator_list = []
        class Response:
            def __init__(self, status_code, content):
                self.status_code, self.content = status_code, content
        scope = {'Query': lambda default='': default, 'ensure_initialized': lambda: None,
                 '_load_env_fallback': lambda name: True, 'JSONResponse': Response,
                 'normalize_answer': lambda text: text.casefold(),
                 '_STATE': {'answer_fn': answer_fn, 'config': {}, 'retriever': None,
                            'valid_titles': {'Register'}}}
        exec(compile(ast.Module(body=[node], type_ignores=[]), '<synthetic-endpoint>', 'exec'), scope)
        return scope['answer']

    def test_generation_outage_is_503_not_an_unanswerable_prediction(self):
        def broken(**kwargs):
            raise RuntimeError('simulated generator outage')
        endpoint = self.endpoint(broken)
        with patch('traceback.print_exc'):
            response = endpoint('A synthetic question')
        self.assertEqual(response.status_code, 503)
        self.assertIn('error', response.content)
        self.assertNotIn('answer_candidate', response.content)

    def test_supported_answer_keeps_public_response_schema(self):
        endpoint = self.endpoint(lambda **kwargs: ([{'answer_candidate': 'Birch', 'sources': ['Register']}], [], {}))
        with patch('builtins.print'):
            response = endpoint('A synthetic question')
        self.assertEqual(response, {'answer_candidate': 'Birch', 'sources': ['Register']})


class AddonTests(unittest.TestCase):
    def addon(self):
        source = (Path(__file__).resolve().parents[1] / 'src' / 'stepwise_multihop.py').read_text()
        tree = ast.parse(source)
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'repair_missing_answer')
        scope = {'deepcopy': deepcopy, 'perf_counter': perf_counter, 'UNANSWERABLE': {'answer_candidate': 'unanswerable', 'sources': []},
                 '_legacy_repair_missing_answer': lambda *args: ('legacy',)}
        exec(compile(ast.Module(body=[node], type_ignores=[]), '<synthetic-addon>', 'exec'), scope)
        return scope['repair_missing_answer']

    def budget(self, replies):
        values = iter(replies)
        class Budget:
            max_calls, max_seconds, calls = 18, 30, 0
            started = perf_counter()
            def call(self, prompt, stage):
                self.calls += 1
                if self.calls > self.max_calls:
                    raise RuntimeError('budget exceeded')
                return next(values)
        return Budget()

    def test_positive_upstream_answer_bypasses_new_addon(self):
        seed = [{'answer_candidate': 'Birch', 'sources': ['Register']}]
        answers, trace = self.addon()(QUESTION, seed, [], object(), None, {}, self.budget([]))
        self.assertEqual(answers, seed)
        self.assertEqual(trace['model_calls'], 0)

    def test_addon_uses_bounded_inference_and_ignores_old_plan(self):
        index = Index(); budget = self.budget(['unanswerable', 'Birch [2]'])
        cfg = {**CONFIG, 'robust_runtime': {'nli_ready': False}}
        with patch.object(rag, 'default_rank', side_effect=lambda q, rows, cfg: rows):
            answers, trace = self.addon()(QUESTION, [{'answer_candidate': 'unanswerable', 'sources': []}],
                [index.seed], object(), index, cfg, budget)
        self.assertEqual(answers[0]['answer_candidate'], 'Birch')
        self.assertEqual(budget.calls, 2)
        self.assertLessEqual(budget.max_calls, 4)
        self.assertTrue(trace['legacy_answer_plan_ignored'])
        self.assertEqual(index.retrievals, [])

    def test_addon_failure_preserves_upstream_response(self):
        seed = [{'answer_candidate': 'unanswerable', 'sources': []}]
        with patch.object(rag, 'answer_robust_question', side_effect=RuntimeError('simulated outage')):
            answers, trace = self.addon()(QUESTION, seed, [], None, None, {}, self.budget([]))
        self.assertEqual(answers, seed)
        self.assertEqual(trace['stop_reason'], 'controller_error_seed_preserved')

    def test_addon_legacy_requires_explicit_opt_in(self):
        result = self.addon()(QUESTION, [], [], None, None, {'final_engine': 'legacy'}, self.budget([]))
        self.assertEqual(result, ('legacy',))


if __name__ == '__main__':
    unittest.main(verbosity=2)
