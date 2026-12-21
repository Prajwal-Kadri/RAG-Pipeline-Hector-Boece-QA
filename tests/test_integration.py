from copy import deepcopy
from types import SimpleNamespace

import pytest

import generate
import integrated_rag
import pipeline
import retrieve_rrf


def test_repeat_padding_preserves_valid_answer_without_shared_source_lists(monkeypatch):
    monkeypatch.setattr(generate, 'call_llm', lambda *a, **kw: '{"answer_candidate":"Dundee","sources":[1]}')
    result = generate.generate_candidates('Where?', [], 'numbered', pad_strategy='repeat')
    assert len(result) == 5 and all(r == {'answer_candidate': 'Dundee', 'sources': ['1']} for r in result)
    result[0]['sources'].append('2')
    assert result[1]['sources'] == ['1']


def test_window_retrieval_adapter_preserves_teammate_bridge_query(monkeypatch):
    import context_rerank
    import llm_client
    first = [{'chunk_id': 'a', 'title': 'Printer', 'text': 'The printer was Badius.'}]
    second = [{'chunk_id': 'b', 'title': 'Badius', 'text': 'He was born at Asse.'}]
    calls = []
    def retrieve(query, retriever, config):
        calls.append(query)
        return first if len(calls) == 1 else second
    monkeypatch.setattr(context_rerank, 'cross_encoder_rerank', lambda q, c, m: c)
    monkeypatch.setattr(llm_client, 'call_llm', lambda *a, **kw: 'Badius birthplace')
    config = {'rrf': {'pool_k': 20}, 'cross_encoder': {'model_name': 'mock'}}
    pool, hop1 = retrieve_rrf.multihop_retrieve('Where was the printer born?', None, config, {}, retrieve)
    assert calls == ['Where was the printer born?', 'Badius birthplace']
    assert hop1 == first and pool[1]['hop_query'] == 'Badius birthplace'
    assert 'hop_query' not in second[0]


def test_second_hop_ranking_uses_followup_and_restores_original_text(monkeypatch):
    pool = [{'chunk_id': 'a', 'title': 'One', 'text': 'First fact.'},
            {'chunk_id': 'b', 'title': 'Two', 'text': 'Linked fact.', 'hop_query': 'Bridge birthplace'}]
    before = deepcopy(pool)
    queries = []
    def rank(query, contexts, model):
        queries.append(query)
        assert all(c['text'].startswith(c['title']+'\n') for c in contexts)
        return [{**c, 'score': (9 if query == 'Bridge birthplace' else 1 if c['chunk_id']=='b' else 5)} for c in contexts]
    monkeypatch.setattr(pipeline, 'cross_encoder_rerank', rank)
    ranked = pipeline.rank_context_pool('Original', pool, {'cross_encoder': {'model_name': 'mock'}}, True, True)
    assert queries == ['Original', 'Bridge birthplace']
    assert ranked[0]['chunk_id'] == 'b' and ranked[0]['text'] == 'Linked fact.'
    assert pool == before


def test_integrated_postprocessing_uses_observed_repair_evidence(monkeypatch):
    events = []
    initial = [{'answer_candidate': 'unanswerable', 'sources': []}]
    repaired = [{'answer_candidate': 'Asse', 'sources': ['Badius']}]
    evidence = [{'id': 'E0', 'title': 'Badius', 'text': 'Badius was born at Asse.'}]
    context = {'chunk_id': 'a', 'title': 'Printer', 'text': 'The printer was Badius.'}
    monkeypatch.setattr(integrated_rag, 'multihop_retrieve', lambda *a, **kw: ([context], [context]))
    monkeypatch.setattr(integrated_rag, 'rank_context_pool', lambda q, p, c, **kw: p)
    monkeypatch.setattr(integrated_rag, 'select_contexts', lambda *a, **kw: [context])
    monkeypatch.setattr(integrated_rag, 'generate_assembled_candidates', lambda *a: (events.append('assembly') or initial, {}))
    def repair(q, seed, trace, index, config, budget):
        assert seed == initial and trace['contexts'] == [context]
        events.append('repair')
        return repaired, ['Badius'], {'evidence': evidence}
    monkeypatch.setattr(integrated_rag, 'repair_answer', repair)
    def cite(answers, question, contexts, config):
        assert answers == repaired and contexts[0]['text'] == evidence[0]['text']
        events.append('cite')
        return answers
    monkeypatch.setattr(integrated_rag, 'filter_and_attribute_citations', cite)
    monkeypatch.setattr(integrated_rag, 'abstention_features', lambda *a: events.append('features') or {'already_abstained': False})
    monkeypatch.setattr(integrated_rag, 'should_abstain', lambda f, c: True)
    index = SimpleNamespace(articles=[], units=[])
    config = {'generation': {'top_k_contexts': 10}, 'sentence_windows': {}, 'answer_assembly': {}}
    answers, _, trace = integrated_rag.answer_integrated_question('Where?', config, index, {'requirements': ['place']})
    assert events == ['assembly', 'repair', 'cite', 'features']
    assert answers == initial and trace['repaired_answers'] == repaired


def test_integration_runner_rejects_test_before_reading_files(monkeypatch):
    import evaluate_integration_dev
    monkeypatch.setattr('sys.argv', ['evaluate_integration_dev.py', '--questions', 'data/questions_test.jsonl'])
    with pytest.raises(ValueError, match='never tune on test'):
        evaluate_integration_dev.main()


def test_integration_calibration_rejects_test_before_reading_files(monkeypatch):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1]/'scripts/calibrate_integration_dev.py'
    spec = importlib.util.spec_from_file_location('calibrate_integration_dev', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr('sys.argv', ['calibrate_integration_dev.py', '--questions', 'data/questions_test.jsonl'])
    with pytest.raises(ValueError, match='never calibrate on test'):
        module.main()
