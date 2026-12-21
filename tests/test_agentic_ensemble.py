from copy import deepcopy
import hashlib
from types import SimpleNamespace

import pytest

import agentic_ensemble as ensemble
from evidence_repair import RepairBudget,RepairResponseError
from relation_repair import RoleLedger


def scripted(responses):
    events,prompts=[],[]
    def model(prompt,stage,timeout):
        events.append(stage);prompts.append(prompt)
        expected,result=responses.pop(0)
        assert stage==expected and timeout<=10
        return result
    return RepairBudget(model,max_calls=6,max_seconds=45),events,prompts


def ledger():
    result=RoleLedger();result.add('Ada printed the volume.','Volume',['w0']);return result


def role_trace(text='Ada printed the volume.'):
    return {'evidence':[{'id':'E0','title':'Volume','text':text,'origins':['w0']}], 'active_ids':['E0'],'bindings':{}}


def test_agent_parser_accepts_answer_quotes_search_and_equivalent_json():
    answer=ensemble.parse_agent_response('ANSWER | Larch\nSOURCE | E0 | Ada was born in Larch.')
    assert answer['answer']=='Larch' and answer['evidence'][0]['source_id']=='E0'
    search=ensemble.parse_agent_response('SEARCH | E0 | Ada printed the volume. | Ada birthplace')
    assert search['action']=='SEARCH'
    assert ensemble.parse_agent_response('{"answer_candidate":60,"evidence":[]}')['answer']=='60'


@pytest.mark.parametrize('raw',['not an answer','ANSWER |','{"answer_candidate":null}',
                               '{"answer_candidate":NaN}', '{"action":"SEARCH","query":42}',
                               'ANSWER | Larch\nSOURCE | E0'])
def test_malformed_agent_output_is_not_an_explicit_abstention(raw):
    with pytest.raises((ValueError,KeyError,TypeError)):ensemble.parse_agent_response(raw)


def test_search_requires_a_real_linking_quote_and_blocks_unobserved_names():
    data=ledger();question='Where was the printer born?'
    result=ensemble.parse_agent_response('SEARCH | E0 | Ada printed the volume. | Ada birthplace')
    query,proof=ensemble.search_gate(result,question,data)
    assert query=='Ada birthplace' and proof['quote']=='Ada printed the volume.'
    for bad in [dict(result,query='Zara birthplace'),dict(result,quote='Ada printed it in 1536.')]:
        with pytest.raises(ValueError):ensemble.search_gate(bad,question,data)


def test_question_only_search_cannot_add_an_unobserved_entity():
    data=ledger();q='Where was the printer born?'
    good={'source_id':'QUESTION','quote':'the printer','query':'printer birthplace'}
    assert ensemble.search_gate(good,q,data)[0]=='printer birthplace'
    with pytest.raises(ValueError):ensemble.search_gate(dict(good,query='Zara birthplace'),q,data)


def test_grounding_failure_is_explicit_and_cannot_publish_positive_candidate():
    response=ensemble.parse_agent_response('ANSWER | Larch\nSOURCE | E0 | Ada was born in Larch.')
    candidate,proofs,errors=ensemble.grounded_answer(response,ledger())
    assert ensemble.is_abstention(candidate) and errors and not proofs


def test_judge_selection_is_blinded_and_cannot_rewrite_the_answer():
    q='Where was Ada born?';candidates={'A':{'answer_candidate':'Larch','sources':['A']},
                                    'B':{'answer_candidate':'Birch','sources':['B']}}
    budget,_,prompts=scripted([('judge_rerank','SELECT | 1 | I might invent Anotherplace, but must select the evidence-supported candidate')])
    result,verdict=ensemble.rerank(q,candidates,{},ledger(),budget)
    assert result==candidates[verdict['slot_order'][0]]
    assert result['answer_candidate'] in ('Larch','Birch')
    assert 'baseline' not in prompts[0].casefold() and '80%' not in prompts[0]


def test_two_abstentions_skip_the_judge_without_changing_the_output():
    budget,events,_=scripted([])
    answer,verdict=ensemble.rerank('Q',{'A':ensemble.UNANSWERABLE,'B':ensemble.UNANSWERABLE},{},ledger(),budget)
    assert answer==ensemble.UNANSWERABLE and not verdict['judge_called'] and not events


def test_independent_agent_searches_then_answers_before_blinded_judging():
    q='Where was the printer of the volume born?'
    order=['A','B'] if hashlib.sha256(q.encode()).digest()[0]%2 else ['B','A']
    budget,events,prompts=scripted([
        ('agent_B','SEARCH | E0 | Ada printed the volume. | Ada birthplace'),
        ('agent_B','ANSWER | Larch\nSOURCE | E1 | Ada was born in Larch.'),
        ('judge_rerank',f'SELECT | {order.index("B")+1} | The birthplace is explicitly supported'),
    ])
    def retrieve(query):
        assert query=='Ada birthplace' and events==['agent_B']
        return [{'chunk_id':'w1','title':'Ada','text':'Ada was born in Larch.'}],[]
    original=deepcopy(ensemble.UNANSWERABLE)
    selected,b,_,audit=ensemble.answer_ensemble(q,original,role_trace(),{},SimpleNamespace(retrieve=retrieve),{},budget)
    assert selected==b=={'answer_candidate':'Larch','sources':['Ada']}
    assert audit['judge']['selected_agent']=='B' and len(audit['tools'])==1
    assert 'Candidate 1:' not in prompts[0] and original==ensemble.UNANSWERABLE


def test_blocked_search_is_not_executed_and_tool_budget_is_consumed():
    budget,events,_=scripted([
        ('agent_B','SEARCH | E0 | Ada was the printer in 1536. | Ada birthplace'),
        ('agent_B','ANSWER | unanswerable'),
    ])
    selected,_,_,audit=ensemble.answer_ensemble('Where was the printer born?',ensemble.UNANSWERABLE,role_trace(),{},
                 SimpleNamespace(retrieve=lambda q:pytest.fail('Unproved tool action must not execute')),{},budget)
    assert ensemble.is_abstention(selected) and 'blocked' in audit['tools'][0]
    assert events==['agent_B','agent_B']


def test_agent_b_never_receives_agent_a_answer():
    baseline={'answer_candidate':'UniqueBaselineAnswer','sources':['Volume']}
    budget,_,prompts=scripted([('agent_B','ANSWER | unanswerable'),('judge_rerank','SELECT | NONE | Unsupported')])
    _,_,_,_=ensemble.answer_ensemble('Who printed it?',baseline,role_trace(),{},None,{},budget)
    assert 'UniqueBaselineAnswer' not in prompts[0] and 'UniqueBaselineAnswer' in prompts[1]


def test_prior_multiline_proofs_are_checked_without_losing_source_text():
    typed={'evidence':[{'id':'E0','title':'Volume','text':'Ada\nprinted the volume.','origins':['w0']}],
           'components':{'R0':{'status':'SUPPORTED','witnesses':[{'source_id':'E0','quote':'Ada\nprinted the volume.'}]}}}
    budget,_,_=scripted([('agent_B','ANSWER | unanswerable'),('judge_rerank','SELECT | NONE | Unsupported')])
    _,_,_,audit=ensemble.answer_ensemble('Who printed?',{'answer_candidate':'Ada','sources':['Volume']},{},typed,None,{},budget)
    assert audit['agent_A_proofs'][0]['quote']=='Ada\nprinted the volume.'


def test_structural_failures_and_api_failures_propagate():
    budget,_,_=scripted([('agent_B','bad output'),('agent_B','still bad')])
    with pytest.raises(RepairResponseError):
        ensemble.answer_ensemble('Q',ensemble.UNANSWERABLE,role_trace(),{},None,{},budget)
    def broken(*args):raise RuntimeError('API failure')
    with pytest.raises(RuntimeError,match='API failure'):
        ensemble.answer_ensemble('Q',ensemble.UNANSWERABLE,role_trace(),{},None,{},RepairBudget(broken))


def test_budget_exhaustion_preserves_existing_candidate_without_publishing_new_guess():
    baseline={'answer_candidate':'Ada','sources':['Volume']}
    budget,events,_=scripted([]);budget.max_calls=1
    selected,_,_,audit=ensemble.answer_ensemble('Who printed?',baseline,role_trace(),{},None,{},budget)
    assert selected==baseline and audit['stop_reason']=='budget_preserved_A' and not events


def test_ensemble_runner_rejects_test_before_loading_files(monkeypatch):
    import evaluate_ensemble_dev
    monkeypatch.setattr('sys.argv',['evaluate_ensemble_dev.py','--questions','data/questions_test.jsonl'])
    with pytest.raises(ValueError,match='never tune on test'):evaluate_ensemble_dev.main()
