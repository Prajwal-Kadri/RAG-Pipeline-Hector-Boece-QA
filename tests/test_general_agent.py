"""Synthetic regression cases; no real assignment questions or API calls."""
from copy import deepcopy
from types import SimpleNamespace
import json

import pytest

import general_agent as agent
from evidence_repair import RepairBudget, RepairResponseError
from relation_repair import RoleLedger


def step(identifier='S0', question='Who won the award?', kind='entity', **extra):
    return dict(id=identifier, question=question, kind=kind, constraints=[], source='',
                precision='unspecified', dependencies=[], **extra)


def test_plan_accepts_new_relations_and_multiple_outputs():
    q='Where did the award recipient live and work?'
    obj = {'steps': [step(), step('S1', 'Where did $S0 live?'), step('S2', 'Where did $S0 work?')],
           'outputs': ['S1', 'S2']}
    plan = agent.parse_plan(obj, q)
    assert plan['steps'][1]['dependencies'] == ['S0']
    assert plan['outputs'] == ['S1', 'S2']


@pytest.mark.parametrize('change', [
    lambda p: p['steps'][0].update(question='Who followed $S1?'),
    lambda p: p['steps'][0].update(question='Who won in 1901?'),
    lambda p: p['steps'][0].update(constraints=['an invented constraint']),
    lambda p: p['steps'][0].update(source='a guessed source'),
    lambda p: p.update(outputs=['S5']),
])
def test_plan_rejects_forward_links_invented_constraints_and_unknown_outputs(change):
    plan = {'steps': [step()], 'outputs': ['S0']}
    change(plan)
    with pytest.raises((ValueError, TypeError)):
        agent.parse_plan(plan, 'Who won the award?')


def test_grounding_accepts_unfamiliar_relation_wording_without_verb_veto():
    ledger = RoleLedger()
    ledger.add('The recipient was Ada Vale, selected unanimously.', 'Prize archive', ['w0'])
    candidate = {'value': 'Ada Vale', 'evidence': [
        {'source_id': 'E0', 'quote': 'The recipient was Ada Vale, selected unanimously.'}]}
    result, error = agent.grounded_candidate(candidate, step(), ledger, ['E0'], [], 160)
    assert result['value'] == 'Ada Vale' and not error
    candidate['evidence'][0]['quote'] = 'An invented quotation'
    assert agent.grounded_candidate(candidate, step(), ledger, ['E0'], [], 160)[0] is None


def test_complete_date_still_requires_requested_precision():
    ledger = RoleLedger(); ledger.add('On 18 March 1901 the award was made.', 'Archive', ['w0'])
    s = step(kind='date'); s['precision'] = 'full_date'
    candidate = {'value': '1901', 'evidence': [{'source_id': 'E0', 'quote': 'On 18 March 1901 the award was made.'}]}
    assert agent.grounded_candidate(candidate, s, ledger, ['E0'], [], 160)[0] is None
    candidate['value'] = '18 March 1901'
    assert agent.grounded_candidate(candidate, s, ledger, ['E0'], [], 160)[0] is not None


def test_structural_errors_retry_but_api_failures_propagate():
    responses = iter(['bad JSON', 'still bad'])
    budget = RepairBudget(lambda *args: next(responses))
    with pytest.raises(RepairResponseError):
        agent.checked_call('prompt', agent.parse_candidates, budget, 'stage')
    def broken(*args):
        raise RuntimeError('Gateway failure')
    with pytest.raises(RuntimeError, match='Gateway failure'):
        agent.checked_call('prompt', agent.parse_candidates, RepairBudget(broken), 'stage')


def test_bad_planner_falls_back_to_original_question_without_guessing_facts():
    replies = iter(['{"steps":[],"outputs":[]}', '{"steps":[],"outputs":[]}'])
    question = 'Which researcher received the award?'
    plan = agent.plan_question(question, RepairBudget(lambda *args: next(replies)))
    assert plan['planner_fallback'] and plan['outputs'] == ['S0']
    assert plan['steps'][0]['question'] == question and plan['steps'][0]['dependencies'] == []


def test_alternative_bridge_rebuilds_descendants_without_stale_bindings(monkeypatch):
    plan = {'steps': [step(), step('S1', 'Where did $S0 live?')], 'outputs': ['S1']}
    plan = agent.parse_plan(plan, 'Where did the award recipient live?')
    monkeypatch.setattr(agent, 'plan_question', lambda *args: plan)
    def candidate(value, source='E0'):
        return {'value': value, 'kind': 'entity', 'role': 'role',
                'proofs': [{'source_id': source, 'source_title': 'Archive', 'quote': 'Ada Vale and Bea Vale.'}]}
    seen = []
    def resolve(s, role, q, bindings, *args, **kwargs):
        seen.append((s['id'], role, deepcopy(bindings)))
        if s['id'] == 'S0':
            return [candidate('Ada Vale'), candidate('Bea Vale')], '', ''
        if bindings['S0']['value'] == 'Ada Vale':
            return [], 'No residence is recorded for this identity', ''
        return [candidate('Birch')], '', ''
    monkeypatch.setattr(agent, 'resolve_role', resolve)
    monkeypatch.setattr(agent, 'retrieve_missing', lambda *args: False)
    def final(q, p, bindings, *args):
        assert bindings['S0']['value'] == 'Bea Vale' and bindings['S1']['value'] == 'Birch'
        return {'answer_candidate': 'Birch', 'sources': ['Archive']}, ''
    monkeypatch.setattr(agent, 'final_answer', final)
    index = SimpleNamespace(retrieve=lambda q: ([{'chunk_id': 'w0', 'title': 'Archive',
                                                  'text': 'Ada Vale and Bea Vale.'}], []))
    budget = RepairBudget(lambda *args: pytest.fail('Unexpected model call'), max_calls=14)
    answer, trace = agent.answer_question('Where did the award recipient live?', index, {}, budget)
    assert answer['answer_candidate'] == 'Birch'
    assert trace['alternatives'] == 1 and trace['backtracks'][0]['invalidated_steps'] == ['S1']
    descendant_calls = [s for s in seen if s[0] == 'S1']
    assert [s[2]['S0']['value'] for s in descendant_calls] == ['Ada Vale', 'Bea Vale']
    assert all('S1' not in s[2] for s in descendant_calls)


def test_semantic_rejection_cannot_publish_an_exact_but_unrelated_quote(monkeypatch):
    ledger = RoleLedger(); ledger.add('Ada Vale attended the ceremony.', 'Archive', ['w0'])
    proposed = {'candidates': [{'value': 'Ada Vale', 'evidence': [
        {'source_id': 'E0', 'quote': 'Ada Vale attended the ceremony.'}]}],
        'missing_reason': '', 'search_query': ''}
    responses = iter([json.dumps(proposed), json.dumps({'verdicts': {
        'C0': {'status': 'MISSING', 'reason': 'Attendance does not establish receiving the award'}}})])
    budget = RepairBudget(lambda *args: next(responses))
    trace = {'attempts': []}
    choices, reason, _ = agent.resolve_role(step(), 'Who won the award?', 'Who won the award?', {},
        ledger, SimpleNamespace(articles=[]), budget, agent.DEFAULTS, trace)
    assert not choices and 'Attendance' in reason


def test_single_question_runner_has_no_evaluation_or_cached_prediction_arguments(monkeypatch):
    import run_general_agent
    monkeypatch.setattr('sys.argv', ['run_general_agent.py', '--questions', 'questions_test.jsonl'])
    with pytest.raises(SystemExit):
        run_general_agent.main()
