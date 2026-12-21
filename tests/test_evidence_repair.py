from copy import deepcopy
from types import SimpleNamespace

import pytest

import evidence_repair as repair


def seed(text='Ada printed the volume.', requirements=None, answers=None):
    requirements = requirements or ['Where was the printer of the volume born?']
    context = {'chunk_id': 'w0:0-1', 'title': 'Volume', 'text': text, 'unit_start': 0, 'unit_end': 1}
    trace = {'plan': {'answer_style': 'short_span', 'requirements': requirements},
             'contexts': [context], 'chains': [{'title':'Volume','text':text,'source_chunk_ids':['w0:0-1']}],
             'raw_evidence': [], 'missing_requirements':['R0']}
    return answers or [{'answer_candidate':'unanswerable','sources':[]}], trace


def scripted(responses):
    events=[]
    def model(prompt, stage, timeout):
        events.append(stage)
        assert timeout <= 10
        expected_stage, result = responses.pop(0)
        assert stage == expected_stage
        return result
    return model, events


def no_search():
    return SimpleNamespace(retrieve=lambda query: pytest.fail('Retrieval must not execute'))


def test_wrong_context_reference_can_be_fixed_without_new_retrieval():
    answers, trace = seed()
    trace['chains'].append({'title':'Birth','text':'Ada was born in Larch.'})
    trace['contexts'].append({'chunk_id':'w1:0-1','title':'Birth','text':'Ada was born in Larch.'})
    trace['raw_evidence']=[{'requirement_id':'R0','context_id':'C0','span':'Larch'}]
    original=deepcopy(trace)
    model,events=scripted([('verify_answer','SUPPORTED')])
    result,_,audit=repair.repair_answer('Where was Ada born?',answers,trace,no_search(),{},repair.RepairBudget(model))
    assert result[0]['answer_candidate']=='Larch'
    assert audit['stop_reason']=='reference_repair_supported'
    assert audit['reference_repairs'][0]['after']['context_id']=='C1'
    assert events==['verify_answer']
    assert trace==original


def test_good_seed_answer_is_verified_and_preserved():
    answers,trace=seed('Ada was born in Larch.',answers=[{'answer_candidate':'Larch','sources':['Volume']}])
    model,events=scripted([('verify_answer','SUPPORTED')])
    result,_,audit=repair.repair_answer('Where was Ada born?',answers,trace,no_search(),{},repair.RepairBudget(model))
    assert result==answers
    assert audit['stop_reason']=='seed_supported'
    assert events==['verify_answer']


def test_partial_components_are_preserved_and_remaining_parts_are_source_selected():
    text='They needed permission to leave. They wore a gown and ate bread.'
    answers,trace=seed(text,['movement','clothing','food'])
    trace['plan']['answer_style']='explanation'
    trace['raw_evidence']=[{'requirement_id':'R0','context_id':'C0','span':'They needed permission to leave.'}]
    model,events=scripted([('select_source','R1 | E1 | a gown\nR2 | E1 | bread'),('verify_answer','SUPPORTED')])
    result,_,audit=repair.repair_answer('How were movement, clothing and food regulated?',answers,trace,no_search(),{},repair.RepairBudget(model))
    assert result[0]['answer_candidate']==text
    assert audit['extractions'][0]['missing_requirements']==[]
    assert events==['select_source','verify_answer']


def test_unsupported_entity_bridge_is_blocked_before_retrieval():
    answers,trace=seed()
    model,events=scripted([
        ('select_source','R0 | NONE | unsupported'),
        ('repair_controller','FOLLOW | R0 | E0 | Ada | Ada printed the later edition | birthplace'),
        ('verify_bridge','MISSING | the cited source does not establish the later edition'),
        ('repair_controller','STOP'),
    ])
    result,_,audit=repair.repair_answer('Where was the printer born?',answers,trace,no_search(),{},repair.RepairBudget(model))
    assert result[0]['answer_candidate']=='unanswerable'
    assert audit['bridge_checks'][0]['status']=='MISSING'
    assert 'blocked' in audit['actions'][0]


def test_verified_bridge_is_followed_and_new_answer_is_verified():
    answers,trace=seed()
    model,events=scripted([
        ('select_source','R0 | NONE | unsupported'),
        ('repair_controller','FOLLOW | R0 | E0 | Ada | Ada printed the volume | birthplace'),
        ('verify_bridge','SUPPORTED'),
        ('select_source','R0 | E1 | Larch'),
        ('verify_answer','SUPPORTED'),
    ])
    queries=[]
    def retrieve(query):
        assert events[-1]=='verify_bridge'
        queries.append(query)
        return [{'chunk_id':'w1:0-1','title':'Ada','text':'Ada was born in Larch.'}],[]
    result,_,audit=repair.repair_answer('Where was the printer of the volume born?',answers,trace,
                                       SimpleNamespace(retrieve=retrieve),{},repair.RepairBudget(model))
    assert queries==['Ada birthplace']
    assert result[0]['answer_candidate']=='Larch'
    assert audit['stop_reason']=='retrieval_repair_supported'
    assert events==['select_source','repair_controller','verify_bridge','select_source','verify_answer']


def test_search_cannot_bypass_entity_gate_by_introducing_a_new_name():
    answers,trace=seed()
    model,_=scripted([
        ('select_source','R0 | NONE | unsupported'),
        ('repair_controller','SEARCH | R0 | Zara birthplace'),
        ('repair_controller','STOP'),
    ])
    result,_,audit=repair.repair_answer('Where was the printer born?',answers,trace,no_search(),{},repair.RepairBudget(model))
    assert result[0]['answer_candidate']=='unanswerable'
    assert audit['actions'][0]['blocked'].startswith('Search introduced unverified')


def test_call_budget_does_not_publish_unverified_candidate():
    answers,trace=seed()
    model,events=scripted([])
    result,_,audit=repair.repair_answer('Where?',answers,trace,no_search(),{},repair.RepairBudget(model,max_calls=1))
    assert result[0]['answer_candidate']=='unanswerable'
    assert not events
    assert audit['model_calls']<=1


def test_invalid_verifier_response_propagates_instead_of_becoming_abstention():
    answers,trace=seed(answers=[{'answer_candidate':'Ada','sources':['Volume']}])
    model,_=scripted([('verify_answer','perhaps'),('verify_answer','unclear')])
    with pytest.raises(repair.RepairResponseError):
        repair.repair_answer('Who printed the volume?',answers,trace,no_search(),{},repair.RepairBudget(model))


def test_reanchor_does_not_guess_between_distinct_sources():
    chains=[{'title':'A','text':'Ada lived here.'},{'title':'B','text':'Ada lived elsewhere.'},{'title':'C','text':'No name.'}]
    evidence=[{'requirement_id':'R0','context_id':'C2','span':'Ada'}]
    corrected,repairs=repair.reanchor_evidence(chains,evidence)
    assert corrected==evidence and repairs==[]


def test_ledger_has_a_hard_word_budget():
    ledger=repair.EvidenceLedger(max_words=5)
    ledger.add_contexts([{'chunk_id':'1','title':'A','text':'One two three four.'},
                         {'chunk_id':'2','title':'B','text':'Five six seven.'}])
    assert ledger.word_count==4
    assert len(ledger.items)==1


def test_display_span_failure_falls_back_to_actual_source_not_model_text():
    ledger=repair.EvidenceLedger()
    ledger.add_contexts([{'chunk_id':'1','title':'Count','text':'The total was forty-two.'}])
    plan={'answer_style':'short_span','requirements':['total']}
    answers,trace=repair.assemble_selected(plan,ledger,{}, {'R0':[('E0','42 invented members')]},{})
    assert answers[0]['answer_candidate']=='The total was forty-two.'
    assert trace['source_sentence_fallbacks']


def test_extraction_can_ignore_repeated_locked_rows_without_replacing_them():
    ledger=repair.EvidenceLedger()
    ledger.add_contexts([{'chunk_id':'1','title':'Rules','text':'They wore a gown. They ate bread.'}])
    model,_=scripted([('select_source','R0 | E0 | a gown\nR1 | E1 | bread')])
    result=repair.source_selections('What clothing and food?',{'requirements':['clothing','food']},ledger,
                                    {'R0':['E0']},'',repair.RepairBudget(model))
    assert result=={'R1':[('E1','bread')]}


def test_bridge_verifier_format_failure_is_not_silently_blocked():
    answers,trace=seed()
    model,_=scripted([
        ('select_source','R0 | NONE | unsupported'),
        ('repair_controller','FOLLOW | R0 | E0 | Ada | Ada printed the volume | birthplace'),
        ('verify_bridge','perhaps'),('verify_bridge','unclear'),
    ])
    with pytest.raises(repair.RepairResponseError):
        repair.repair_answer('Where was the printer born?',answers,trace,no_search(),{},repair.RepairBudget(model))


def test_source_selection_can_return_ids_only():
    ledger=repair.EvidenceLedger()
    ledger.add_contexts([{'chunk_id':'1','title':'City','text':'Ada was born in Larch.'}])
    model,_=scripted([('select_source','R0=E0')])
    result=repair.source_selections('Where was Ada born?',{'requirements':['birthplace']},ledger,{},'',repair.RepairBudget(model))
    assert result=={'R0':[('E0','-')]}


def test_single_missing_requirement_can_use_a_bare_source_id():
    ledger=repair.EvidenceLedger()
    ledger.add_contexts([{'chunk_id':'1','title':'City','text':'Ada was born in Larch.'}])
    model,_=scripted([('select_source','[E0]')])
    result=repair.source_selections('Where?',{'requirements':['identity','birthplace']},ledger,{'R0':['E0']},'',repair.RepairBudget(model))
    assert result=={'R1':[('E0','-')]}


def test_bridge_neighborhood_uses_only_observed_same_passage_context():
    ledger=repair.EvidenceLedger()
    ledger.add_contexts([{'chunk_id':'1','title':'Ada','text':'Ada printed the volume. She lived in Larch.'},
                         {'chunk_id':'2','title':'Another','text':'Unrelated text.'}])
    assert [item['id'] for item in ledger.neighborhood('E1')]==['E0','E1']


def test_bridge_neighborhood_always_contains_its_cited_source():
    ledger=repair.EvidenceLedger()
    ledger.add('Ada printed it.','Ada',[])
    assert ledger.neighborhood('E0')==ledger.items
