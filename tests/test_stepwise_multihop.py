"""Synthetic controller checks; no assignment questions or network calls."""
from types import SimpleNamespace
import pytest
from evidence_repair import RepairBudget
from relation_repair import RoleLedger
import stepwise_multihop as agent


def test_existing_complex_answer_is_preserved_without_model_or_retrieval():
    seed = [{'answer_candidate': 'Permission was required. Students wore one gown and received bread.',
             'sources': ['Archive']}]
    budget = RepairBudget(lambda *args: pytest.fail('Positive answers bypass the controller'))
    result, trace = agent._legacy_repair_missing_answer('Describe the requirements.', seed, [], {}, None, {}, budget)
    assert result == seed and result is not seed and trace['model_calls'] == 0
    assert trace['stop_reason'] == 'positive_seed_preserved'


def test_value_and_source_both_need_grounding():
    ledger = RoleLedger(); ledger.add('Ada Vale received the award.', 'Archive', ['w0'])
    action = {'action': 'FOLLOW', 'source_id': 'E0', 'value': 'Ada Vale',
              'quote': 'Ada Vale received the award.'}
    assert agent.ground(action, ledger)['value'] == 'Ada Vale'
    action['value'] = 'Invented Person'
    with pytest.raises(ValueError):
        agent.ground(action, ledger)


def test_verified_bridge_flows_into_existing_span_assembly(monkeypatch):
    responses = iter([
        ('bridge_task', 'Who received the Aurora Medal?'),
        ('bridge_extract_identity', 'R0 | C0 | Ada Vale'),
        ('bridge_verify_link', 'YES'),
        ('bridge_next_question', 'Where was Ada Vale born?'),
        ('bridge_assemble', 'R0 | C1 | Birch'),
        ('bridge_verify_target', 'YES'),
        ('bridge_verify_final', 'YES'),
    ])
    events = []
    def model(prompt, stage, timeout):
        expected, value = next(responses); assert stage == expected
        events.append(stage); return value
    def retrieve(query):
        if 'Ada Vale' not in query:
            return [], []
        assert events[-1] == 'bridge_next_question'
        return [{'chunk_id': 'w1', 'title': 'Ada Vale', 'text': 'Ada Vale was born in Birch.'}], []
    monkeypatch.setattr(agent, 'read_entity', lambda *args: [])
    observed = [{'text': 'Ada Vale received the Aurora Medal.', 'title': 'Award record', 'origins': ['w0']}]
    plan = {'answer_style': 'short_span', 'requirements': ['Where was the recipient born?']}
    answer, trace = agent._legacy_repair_missing_answer('Where was the Aurora Medal recipient born?',
        [agent.UNANSWERABLE], observed, plan, SimpleNamespace(retrieve=retrieve), {},
        RepairBudget(model, max_calls=18))
    assert answer[0] == {'answer_candidate': 'Birch', 'sources': ['Award record', 'Ada Vale']}
    assert trace['stop_reason'] == 'assembly_chain_supported' and trace['searches'] == 2
    assert trace['assemblies'][0]['assembly']['missing_requirements'] == []


def test_direct_question_stays_with_upstream_system():
    budget = RepairBudget(lambda *args: 'READY', max_calls=18)
    answer, trace = agent._legacy_repair_missing_answer('Who received the medal?', [agent.UNANSWERABLE],
                                               [], {}, None, {}, budget)
    assert answer == [agent.UNANSWERABLE] and trace['stop_reason'] == 'no_missing_bridge'


def test_queries_cannot_add_an_unobserved_entity():
    query = agent.make_query('Where was InventedPerson born?', 'Where was the recipient born?', [])
    assert 'InventedPerson' not in query
    query = agent.make_query('birthplace', 'Where was the recipient born?', [{'value': 'Ada Vale'}])
    assert query.startswith('Ada Vale')


def test_controller_format_failure_preserves_upstream_answer_explicitly():
    budget = RepairBudget(lambda *args: '', max_calls=18)
    answer, trace = agent._legacy_repair_missing_answer('Where was the recipient born?', [agent.UNANSWERABLE],
        [], {}, None, {}, budget)
    assert answer == [agent.UNANSWERABLE]
    assert trace['stop_reason'] == 'controller_error_seed_preserved'
    assert trace['controller_error']['type'] == 'RepairResponseError'


@pytest.mark.parametrize('raw,expected', [('YES', 'SUPPORTED'), ('NO', 'MISSING'),
                                         ('SUPPORTED | explicit proof', 'SUPPORTED')])
def test_semantic_classifier_needs_explicit_verdict(raw, expected):
    result = agent.check_relation('Check relation', RepairBudget(lambda *args: raw), 'verify')
    assert result['status'] == expected


def test_same_entity_keeps_evidence_from_multiple_articles():
    ledger = RoleLedger()
    ledger.add('Ada Vale received the award.', 'Award register', ['w0'])
    ledger.add('Ada Vale taught Nora Vale.', 'Teaching register', ['w1'])
    budget = RepairBudget(lambda *args: 'R0 | C0 | Ada Vale\nR0 | C1 | Ada Vale')
    trace = {'identity_extractions': []}
    candidates = agent.extract_identity('Who taught Nora Vale?', 'Where was Nora Vale’s teacher born?',
        [], ledger, set(), budget, trace)
    assert len(candidates) == 1 and len(candidates[0]['supporting_proofs']) == 1
    assert {p['title'] for p in candidates[0]['passages']} == {'Award register', 'Teaching register'}


def test_supplied_name_is_not_reasked_as_a_missing_identity():
    replies = iter(['Who was Nora Vale?', 'READY'])
    budget = RepairBudget(lambda *args: next(replies))
    assert agent.next_identity_task('Where was Nora Vale’s teacher born?', [], [], budget) is None
    assert budget.calls == 2


def test_observed_secondary_relation_is_reactivated_without_a_model_pointer():
    ledger = RoleLedger()
    ledger.add('Ada Vale received the award.', 'Award register', ['w0'])
    ledger.add('Ada Vale taught Nora Vale.', 'Teaching register', ['w1'])
    candidate = agent.ground({'action': 'FOLLOW', 'source_id': 'E0', 'value': 'Ada Vale',
                              'quote': 'Ada Vale received the award.'}, ledger)
    candidate['identity_question'] = 'Who taught Nora Vale?'
    ledger.active.remove('E1'); ledger.word_count -= len(ledger.get('E1')['text'].split())
    before = ledger.observed_words
    assert agent.expand_entity_evidence(candidate, 'Where was Nora Vale’s teacher born?', ledger, [])
    assert 'E1' in ledger.active and 'E1' in ledger.protected
    assert candidate['supporting_proofs'][0]['source_title'] == 'Teaching register'
    assert ledger.observed_words == before
