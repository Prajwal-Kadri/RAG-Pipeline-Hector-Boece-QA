from copy import deepcopy
from types import SimpleNamespace

import pytest

from evidence_repair import EvidenceLedger, RepairBudget, RepairResponseError
from repair_contracts import contract_for, parse_witness_rows, type_failure
import typed_repair


def seed(text='Ada printed the volume.', requirements=None, answer='unanswerable'):
    requirements = requirements or ['Where was the printer born?']
    trace = {'plan': {'answer_style': 'short_span', 'requirements': requirements},
             'contexts': [{'chunk_id': 'w0', 'title': 'Volume', 'text': text}],
             'chains': [{'title': 'Volume', 'text': text, 'source_chunk_ids': ['w0']}],
             'raw_evidence': [], 'missing_requirements': [f'R{i}' for i in range(len(requirements))]}
    return [{'answer_candidate': answer, 'sources': ['Volume'] if answer!='unanswerable' else []}], trace


def scripted(responses):
    events, prompts = [], []
    def model(prompt, stage, timeout):
        events.append(stage); prompts.append(prompt)
        expected, result = responses.pop(0)
        assert stage == expected
        assert timeout <= 10
        return result
    return RepairBudget(model), events, prompts


def no_search():
    return SimpleNamespace(retrieve=lambda q: pytest.fail('Must not search'))


@pytest.mark.parametrize('answer,witness', [
    ('about seventy years of age', 'He died at about seventy years of age.'),
    ('about seventy', 'He died from pneumonia at about seventy.'),
    ('70', 'He died from pneumonia at 70.'),
])
def test_medical_contract_blocks_age_substitution(answer, witness):
    assert type_failure('medical_condition', answer, witness)


def test_contracts_accept_actual_medical_condition_and_documented_choice():
    assert type_failure('medical_condition', 'pneumonia', 'He died from pneumonia.') is None
    assert type_failure('documented_choice', 'wine', 'He chose the wine.') is None
    assert type_failure('documented_choice', 'wine', 'They offered him wine or money.')


def test_date_precision_is_question_derived():
    assert contract_for('On what exact date was the battle?', 'date', True)=='full_date'
    assert type_failure('full_date', '1332', 'The battle was fought in 1332.')
    assert type_failure('full_date', '11 August 1332', 'The battle was fought on 11 August 1332.') is None
    assert type_failure('full_date', '11 August 990', 'The battle was fought on 11 August 990.') is None
    assert type_failure('full_date', '11 August', 'The battle was fought in August.')
    assert type_failure('day_month', '1465', 'He was born in 1465.')
    assert type_failure('day_month', '3 June', 'He was born on 3 June.') is None


def test_supported_verdict_without_a_verbatim_witness_is_rejected():
    ledger=EvidenceLedger(); ledger.add('Ada printed the volume.', 'Volume', [])
    with pytest.raises(ValueError):
        parse_witness_rows('SUPPORTED', ['R0'], ledger)
    for raw in ['R0 | SUPPORTED | E0 | Ada was born here.', 'R0 | SUPPORTED | E9 | Ada']:
        assert parse_witness_rows(raw, ['R0'], ledger)['R0'][0]['status']=='MISSING'


@pytest.mark.parametrize('quote', ['"Ada printed the volume."', "'Ada printed the volume.'", '“Ada printed the volume.”'])
def test_display_quotation_marks_are_normalized_without_relaxing_source_matching(quote):
    ledger=EvidenceLedger();ledger.add('Ada printed the volume.', 'Volume', [])
    row=parse_witness_rows('R0 | SUPPORTED | E0 | '+quote, ['R0'], ledger)['R0'][0]
    assert row['status']=='SUPPORTED' and row['quote']=='Ada printed the volume.'
    bad=parse_witness_rows('R0 | SUPPORTED | E0 | "Ada printed a different work."',['R0'],ledger)['R0'][0]
    assert bad['status']=='MISSING'


def test_component_witnesses_must_cover_every_requested_component():
    ledger=EvidenceLedger(); ledger.add('Ada printed the volume.', 'Volume', [])
    with pytest.raises(ValueError, match='Every requested'):
        parse_witness_rows('R0 | SUPPORTED | E0 | Ada printed', ['R0','R1'], ledger)


def test_bad_proof_for_one_component_does_not_discard_valid_sibling_proof():
    ledger=EvidenceLedger();ledger.add('Ada printed the volume.', 'Volume', [])
    rows=parse_witness_rows('R0 | SUPPORTED | E0 | Ada printed the volume.\nR1 | SUPPORTED | a quote without its source ID', ['R0','R1'], ledger)
    assert rows['R0'][0]['status']=='SUPPORTED'
    assert rows['R1'][0]['status']=='MISSING'
    assert parse_witness_rows('R0 | MISSING | No evidence for this component',['R0'],ledger)['R0'][0]['status']=='MISSING'


def test_verified_seed_preserves_original_answer_and_input_trace():
    answers, trace=seed('Ada was born in Larch.', answer='Larch')
    original=deepcopy(trace)
    budget,events,_=scripted([('verify_components','R0 | SUPPORTED | E0 | Ada was born in Larch.')])
    result,_,audit=typed_repair.repair_answer('Where was Ada born?',answers,trace,no_search(),{},budget)
    assert result==answers and trace==original
    assert audit['components']['R0']['status']=='SUPPORTED'
    assert events==['verify_components']


def test_type_mismatch_overrides_model_supported_verdict():
    answers,trace=seed('He died at seventy years of age.', ['medical condition'], 'seventy years of age')
    budget,_,_=scripted([('verify_components','R0 | SUPPORTED | E0 | He died at seventy years of age.')])
    budget.max_calls=1
    result,_,audit=typed_repair.repair_answer('What medical condition caused his death?',answers,trace,no_search(),{},budget)
    assert result[0]['answer_candidate']=='unanswerable'
    assert audit['type_rejections'] and audit['components']['R0']['status']=='MISSING'


def test_retry_targets_only_failed_component_and_preserves_verified_component():
    answers,trace=seed('They wore a gown. They ate bread.', ['clothing','food'])
    trace['plan']['answer_style']='explanation'
    trace['raw_evidence']=[{'requirement_id':'R0','context_id':'C0','span':'a gown'}]
    budget,events,prompts=scripted([
        ('select_source','R1=NONE'),
        ('verify_components','R0 | SUPPORTED | E0 | They wore a gown.'),
        ('repair_controller','SEARCH | R1 | food'),
        ('select_source','R1=E2'),
        ('verify_components','R1 | SUPPORTED | E2 | They ate soup.'),
    ])
    index=SimpleNamespace(retrieve=lambda q: ([{'chunk_id':'w1','title':'Rules','text':'They ate soup.'}], []))
    result,_,audit=typed_repair.repair_answer('What clothing and food?',answers,trace,index,{},budget)
    assert 'gown' in result[0]['answer_candidate'] and 'soup' in result[0]['answer_candidate']
    assert audit['extractions'][-1]['target_ids']==['R1']
    assert audit['extractions'][-1]['preserved_components']=={'R0':['E0']}
    assert 'Return rows ONLY for R1.' in prompts[-1]
    assert events.count('verify_components')==2


def test_explicit_bridge_record_precedes_followup_retrieval():
    answers,trace=seed()
    budget,events,_=scripted([
        ('select_source','R0=NONE'),
        ('repair_controller','FOLLOW | R0 | E0 | Ada | Ada printed the volume | birthplace'),
        ('verify_bridge','B0 | SUPPORTED | E0 | Ada printed the volume.'),
        ('select_source','R0=E1'),
        ('verify_components','R0 | SUPPORTED | E1 | Ada was born in Larch.'),
    ])
    queries=[]
    def retrieve(q):
        assert events[-1]=='verify_bridge'
        queries.append(q)
        return [{'chunk_id':'w1','title':'Ada','text':'Ada was born in Larch.'}],[]
    result,_,audit=typed_repair.repair_answer('Where was the printer of the volume born?',answers,trace,SimpleNamespace(retrieve=retrieve),{},budget)
    assert queries==['Ada birthplace']
    bridge=audit['bridge_checks'][0]
    assert bridge['entity']=='Ada' and bridge['witnesses'][0]['quote']=='Ada printed the volume.'
    assert result[0]['answer_candidate']=='Ada was born in Larch.'


def test_unsupported_bridge_does_not_execute_retrieval():
    answers,trace=seed()
    budget,_,_=scripted([
        ('select_source','R0=NONE'),
        ('repair_controller','FOLLOW | R0 | E0 | Ada | Ada printed a different work | birthplace'),
        ('verify_bridge','B0 | MISSING | NONE | The source does not identify that work'),
        ('repair_controller','STOP'),
    ])
    result,_,audit=typed_repair.repair_answer('Where was the printer born?',answers,trace,no_search(),{},budget)
    assert result[0]['answer_candidate']=='unanswerable'
    assert audit['bridge_checks'][0]['status']=='MISSING'


def test_short_follow_action_extracts_an_explicit_entity_and_witness_before_search():
    answers,trace=seed()
    budget,events,_=scripted([
        ('select_source','R0=NONE'),
        ('repair_controller','FOLLOW | R0 | E0'),
        ('verify_bridge','B0 | SUPPORTED | E0 | Ada | "Ada printed the volume."'),
        ('select_source','R0=E1'),
        ('verify_components','R0 | SUPPORTED | E1 | "Ada was born in Larch."'),
    ])
    def retrieve(query):
        assert query=='Ada birthplace' and events[-1]=='verify_bridge'
        return [{'chunk_id':'w1','title':'Ada','text':'Ada was born in Larch.'}],[]
    result,_,audit=typed_repair.repair_answer('Where was the printer born?',answers,trace,SimpleNamespace(retrieve=retrieve),{},budget)
    assert 'Larch' in result[0]['answer_candidate']
    assert audit['bridge_checks'][0]['entity']=='Ada'
    assert audit['bridge_checks'][0]['witnesses'][0]['quote']=='Ada printed the volume.'


def test_short_bridge_cannot_invent_an_entity_even_with_a_valid_quote():
    answers,trace=seed()
    budget,_,_=scripted([
        ('select_source','R0=NONE'),
        ('repair_controller','FOLLOW | R0 | E0 | birthplace'),
        ('verify_bridge','B0 | SUPPORTED | E0 | Zara | Ada printed the volume.'),
        ('repair_controller','STOP'),
    ])
    result,_,audit=typed_repair.repair_answer('Where was the printer born?',answers,trace,no_search(),{},budget)
    assert result[0]['answer_candidate']=='unanswerable'
    assert audit['bridge_checks'][0]['status']=='MISSING'


def test_retrieval_cannot_target_an_already_verified_component():
    answers,trace=seed('They wore a gown. They ate bread.', ['clothing','food'])
    trace['raw_evidence']=[{'requirement_id':'R0','context_id':'C0','span':'a gown'}]
    budget,_,_=scripted([
        ('select_source','R1=NONE'),
        ('verify_components','R0 | SUPPORTED | E0 | They wore a gown.'),
        ('repair_controller','SEARCH | R0 | clothing'),
        ('repair_controller','STOP'),
    ])
    _,_,audit=typed_repair.repair_answer('What clothing and food?',answers,trace,no_search(),{},budget)
    assert audit['components']['R0']['status']=='SUPPORTED'
    assert audit['actions'][0]['blocked'].startswith('Retrieval must target a failed component')


def test_bridge_quote_cannot_be_fabricated_even_when_model_says_supported():
    answers,trace=seed()
    budget,_,_=scripted([
        ('select_source','R0=NONE'),
        ('repair_controller','FOLLOW | R0 | E0 | Ada | Ada printed the volume | birthplace'),
        ('verify_bridge','B0 | SUPPORTED | E0 | Ada printed the volume in 1536.'),
        ('repair_controller','STOP'),
    ])
    result,_,audit=typed_repair.repair_answer('Where was the printer born?',answers,trace,no_search(),{},budget)
    assert result[0]['answer_candidate']=='unanswerable'
    assert audit['bridge_checks'][0]['status']=='MISSING'


def test_invalid_component_verifier_format_raises_instead_of_silent_abstention():
    answers,trace=seed('Ada was born in Larch.', answer='Larch')
    budget,_,_=scripted([('verify_components','SUPPORTED'),('verify_components','perhaps')])
    with pytest.raises(RepairResponseError):
        typed_repair.repair_answer('Where was Ada born?', answers, trace, no_search(), {}, budget)
