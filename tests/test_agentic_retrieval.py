import json

import pytest

import agentic_retrieval as agent


def setup_tools(monkeypatch, actions, settings=None):
    config = {
        'rrf': {'pool_k': 20}, 'cross_encoder': {'model_name': 'mock'},
        'generation': {'top_k_contexts': 10, 'num_candidates': 5},
        'agentic_retrieval': {'max_steps': 3, 'max_searches': 3, 'max_reads': 2, **(settings or {})},
    }
    chunks = [
        {'chunk_id': '0', 'title': 'Bridge', 'text': 'The printer was Badius.'},
        {'chunk_id': '1', 'title': 'Badius', 'text': 'His son fled to Geneva.'},
        {'chunk_id': '2', 'title': 'Badius', 'text': 'The cause was religious persecution.'},
    ]
    calls, prompts = [], []
    def retrieve(query, retriever, cfg):
        calls.append(query)
        return chunks[:1] if query == 'Original question?' else chunks[1:2]
    responses = iter(actions)
    def llm(prompt, **kwargs):
        prompts.append(prompt)
        return next(responses)
    monkeypatch.setattr(agent, 'rrf_retrieve', retrieve)
    monkeypatch.setattr(agent, 'cross_encoder_rerank', lambda question, contexts, model: contexts)
    monkeypatch.setattr(agent, 'call_llm', llm)
    retriever = (chunks, None, None, None)
    return config, retriever, calls, prompts


def test_controller_can_search_read_then_finish_with_selected_evidence(monkeypatch):
    config, retriever, queries, prompts = setup_tools(monkeypatch, [
        '{"action":"search","query":"Badius son Geneva"}',
        '{"action":"read","title":"Badius","query":"cause of flight"}',
        '{"action":"finish","evidence_ids":["2"]}',
    ])
    result = agent.agentic_retrieve('Original question?', retriever, config, {})
    assert queries == ['Original question?', 'Badius son Geneva']
    assert result['searches'] == 2 and result['reads'] == 1
    assert result['stop_reason'] == 'controller_finished'
    assert result['contexts'][0]['chunk_id'] == '2'
    assert {chunk['chunk_id'] for chunk in result['seen_chunks']} == {'0', '1', '2'}
    assert len(prompts) == 3
    assert 'religious persecution' in prompts[-1]


def test_finish_stops_without_spending_remaining_budget(monkeypatch):
    config, retriever, queries, prompts = setup_tools(monkeypatch, ['{"action":"finish","evidence_ids":[0]}'])
    result = agent.agentic_retrieve('Original question?', retriever, config, {})
    assert len(prompts) == 1
    assert queries == ['Original question?']
    assert result['reads'] == 0 and result['stop_reason'] == 'controller_finished'


def test_bad_actions_do_not_escape_budgets_or_invent_evidence(monkeypatch):
    config, retriever, queries, prompts = setup_tools(monkeypatch, [
        '{"action":"search","query":"Original question?"}',
        '{"action":"read","title":"Nonexistent article"}',
        '{"action":"search","query":"Badius"}',
        '{"action":"search","query":"Another query"}',
        '{"action":"finish","evidence_ids":["999"]}',
    ], {'max_steps': 5, 'max_searches': 2, 'max_reads': 1})
    result = agent.agentic_retrieve('Original question?', retriever, config, {})
    assert len(prompts) == 5
    assert queries == ['Original question?', 'Badius']
    assert result['searches'] == 2 and result['reads'] == 0
    assert result['stop_reason'] == 'decision_budget'
    assert sum('error' in action for action in result['actions']) == 4
    assert '999' not in {chunk['chunk_id'] for chunk in result['contexts']}


def test_malformed_controller_output_is_bounded_and_retains_real_context(monkeypatch):
    config, retriever, queries, prompts = setup_tools(monkeypatch, ['bad JSON'] * 3)
    result = agent.agentic_retrieve('Original question?', retriever, config, {})
    assert len(prompts) == 3
    assert result['contexts'][0]['text'] == 'The printer was Badius.'
    assert result['stop_reason'] == 'decision_budget'


@pytest.mark.parametrize('raw', ['[]', 'null', '{"action":"delete"}',
    '{"action":"search","query":""}', '{"action":"read","title":42}',
    '{"action":"finish","evidence_ids":[true]}'])
def test_controller_schema_rejects_invalid_actions(raw):
    with pytest.raises(ValueError):
        agent.parse_action(raw)


def test_answer_generation_uses_baseline_prompt_and_ranking(monkeypatch):
    config, retriever, queries, prompts = setup_tools(monkeypatch, ['{"action":"finish"}'])
    config['baseline_rag'] = {'context_reranker': 'cross', 'prompt': 'p1', 'answer_reranker': 'numsources'}
    config['generation'].update(model_name='required-model', temperature=0.7, seed=0)
    calls = []
    def generate(question, contexts, prompt, **kwargs):
        calls.append((question, contexts, prompt, kwargs))
        return [{'answer_candidate': 'Badius', 'sources': ['Bridge']}] * 5
    monkeypatch.setattr(agent, 'generate_candidates', generate)
    answers, titles, trace = agent.answer_agentic_question('Original question?', retriever, config)
    assert answers[0]['answer_candidate'] == 'Badius'
    assert calls[0][2] == 'p1'
    assert calls[0][3]['model_name'] == 'required-model'
    assert calls[0][3]['temperature'] == 0.7
    assert titles == ['Bridge']
