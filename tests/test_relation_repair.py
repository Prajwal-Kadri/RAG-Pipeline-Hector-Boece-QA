from copy import deepcopy
from types import SimpleNamespace

import pytest

from evidence_repair import RepairBudget
import relation_repair as roles


def scripted(rows):
    events=[]
    def model(prompt,stage,timeout):
        events.append(stage)
        expected,value=rows.pop(0)
        assert stage==expected
        return value
    return RepairBudget(model),events


def trace(text='Ada printed the volume.',style='short_span'):
    return {'plan':{'answer_style':style,'requirements':['Where was the printer born?']},
            'evidence':[{'id':'E0','title':'Volume','text':text,'origins':['w0']}]}


def test_plan_must_ground_names_and_reference_only_earlier_roles():
    question='Where was the printer of the volume born?'
    steps=roles.parse_plan('S0 | person | Who printed the volume?\nS1 | place | Where was $S0 born?',question)
    assert steps[1]['dependencies']==['S0']
    for invalid in ['S0 | person | Who is $S1?', 'S0 | person | Who is Ada?', 'S0 | full_date | What happened in 1536?']:
        with pytest.raises(ValueError):roles.parse_plan(invalid,question)


def test_organization_is_not_the_person_being_appointed():
    assert roles.role_failure('person','Chapter of Westhaven','Who was the master?', 'The Chapter appointed Ada.')
    assert roles.role_failure('person','Ada Norr','Who was the master?', 'Ada Norr became master.') is None
    assert roles.role_failure('person','weak','Who was the bishop?', 'The State was weak.')
    assert roles.role_failure('person','Scotland','Who was the translator?', 'A printer in Scotland.')


def test_question_templates_preserve_dependency_direction_without_guessing_entities():
    q='There was a printer who published the 1536 first edition of the translator who substituted Oldport for Newport. Where was the printer born?'
    plan=roles.template_plan(q)
    assert [s['kind'] for s in plan]==['person','person','place']
    assert plan[1]['dependencies']==['S0'] and plan[2]['dependencies']==['S1']
    assert '1536' in plan[1]['question'] and 'Oldport' in plan[0]['question']
    plan=roles.template_plan('Which bishopric was the Abbot of Westhaven who engaged Nela nominated to in 1541?')
    assert [s['kind'] for s in plan]==['person','place'] and '1541' in plan[1]['question']
    assert roles.template_plan('Who succeeded Ari Voss?')[0]['question']=='Who succeeded Ari Voss?'


def test_printer_is_not_the_translator_whose_work_was_printed():
    text="Nela's translation was printed in 1536 by Ada Norr."
    assert roles.role_failure('person','Nela','Who was the printer in 1536?',text)
    assert roles.role_failure('person','Ada Norr','Who was the printer in 1536?',text) is None


def test_original_professor_cannot_be_their_own_successor_even_in_a_mixed_passage():
    passage='Ari Voss was the first professor. Nela Norr was his successor.'
    assert roles.role_failure('person','Ari Voss','Who succeeded Ari Voss in the professorship?',passage)
    assert roles.role_failure('person','Nela Norr','Who succeeded Ari Voss in the professorship?',passage) is None


def test_nominee_is_not_a_bishopric():
    passage='Bishop Ari Voss was nominated to the bishopric of Westhaven in 1541.'
    assert roles.role_failure('place','Ari Voss','Which bishopric in 1541?',passage)
    assert roles.role_failure('place','Westhaven','Which bishopric in 1541?',passage) is None
    assert roles.complete_value('Westhaven','place','Which bishopric?',passage)=='bishopric of Westhaven'


def test_requested_labels_and_geographic_qualifiers_come_from_source():
    assert roles.complete_value('Larch','place','Where was she born?','She was born in Larch, Westhaven.')=='Larch, Westhaven'
    ledger=roles.RoleLedger();ledger.add('King Ari of Westhaven ordered the capture.','Royal history',[])
    assert roles.final_value({'value':'King Ari','kind':'person','value_source_id':'E0'},ledger)=='King Ari of Westhaven'


def test_quantity_routing_does_not_change_just_because_a_bishop_is_mentioned():
    q='In 1531, what was the total membership after Bishop Ari increased it?'
    assert not roles.should_route(q,trace())
    assert roles.template_plan('At the college, who succeeded Ari Voss?')[0]['kind']=='person'


def test_focused_evidence_honors_the_named_source_and_excludes_irrelevant_material():
    ledger=roles.RoleLedger();ledger.add('Ada printed the volume.','Old history',['w0'])
    ledger.add('Ari fought at Westhaven.','Other history',['w1'])
    assert roles.focused_ids('Which battle?',ledger,['Old history'])==['E0']


def test_capture_order_requires_actor_rather_than_captured_person():
    passage='Bishop Nela Norr was captured on the orders of King Ari Voss.'
    assert roles.role_failure('person','Bishop Nela Norr','Who ordered the capture?',passage)
    assert roles.role_failure('person','King Ari Voss','Who ordered the capture?',passage) is None


def test_event_binding_and_edition_year_are_enforced():
    passage='Ari Voss fought at the battle of Westhaven in 1536.'
    assert roles.role_failure('event','Ari Voss','Which battle?',passage)
    assert roles.role_failure('event','Westhaven','Which battle?',passage) is None
    assert roles.role_failure('person','Ari Voss','Who printed the 1522 edition?',passage)


def test_working_memory_evicts_irrelevant_text_without_losing_proof_or_ids():
    ledger=roles.RoleLedger(max_words=6,max_observed_words=20)
    ledger.add('Ada printed.','A',[]);ledger.add('Nela wrote.','B',[]);ledger.add('Ari read.','C',[])
    ledger.protected.add('E0')
    ledger.add('The date was yesterday.','D',[])
    assert ledger.active==['E0','E3'] and ledger.word_count==6
    assert ledger.get('E1')['text']=='Nela wrote.'
    assert 'Nela' not in ledger.render() and 'Ada' in ledger.render()
    observed=ledger.observed_words
    assert ledger.add('Nela wrote.','B',[])=='E1'
    assert ledger.observed_words==observed and 'E0' in ledger.active


def test_value_must_belong_to_cited_passage_not_an_unrelated_visible_article():
    ledger=roles.RoleLedger()
    ledger.add('Ada printed the volume.','Volume',['w0'])
    ledger.add('Nela was born here.','Nela',['w1'])
    budget,_=scripted([('bind_role','VALUE | E0 | Nela | Ada printed the volume.')])
    result=roles.bind_role({'kind':'person'},'Who printed the volume?','Who printed?',{},ledger,budget)
    assert result['status']=='MISSING'


def test_pronouns_can_use_observed_same_passage_antecedent():
    ledger=roles.RoleLedger()
    ledger.add('Ada Norr was the master.','College',['w0'])
    ledger.add('She took charge on 3 June 1483.','College',['w0'])
    budget,_=scripted([('bind_role','VALUE | E1 | Ada Norr | She took charge on 3 June 1483.')])
    result=roles.bind_role({'kind':'person'},'Who took charge?','Who was the master?',{},ledger,budget)
    assert result['status']=='SUPPORTED' and result['value_source_id']=='E0'


def test_article_read_follows_only_a_grounded_role_and_final_answer_is_short(monkeypatch):
    seed=[{'answer_candidate':'wrong','sources':['Volume']}]
    budget,events=scripted([
        ('bind_role','VALUE | E0 | Ada | Ada printed the volume.'),
        ('bind_role','MISSING | birthplace absent'),
        ('bind_role','VALUE | E1 | Larch | Ada was born in Larch.'),
        ('verify_role_chain','SUPPORTED'),
    ])
    def read(entity,role,index):
        assert entity=='Ada' and events[-1]=='bind_role'
        return [{'chunk_id':'read1','title':'Ada','text':'Ada was born in Larch.'}]
    monkeypatch.setattr(roles,'read_entity',read)
    index=SimpleNamespace(articles=[],retrieve=lambda q:([],[]))
    result,_,audit=roles.repair_answer('Where was the printer of the volume born?',seed,trace(),index,{},budget)
    assert result==[{'answer_candidate':'Larch','sources':['Volume','Ada']}]
    assert audit['bindings']['S0']['value']=='Ada' and audit['reads']==1
    assert seed[0]['answer_candidate']=='wrong'


def test_final_chain_rejection_cannot_publish_grounded_but_wrong_role_answer():
    budget,_=scripted([
        ('bind_role','VALUE | E0 | Ada | Ada printed the volume.'),
        ('verify_role_chain','MISSING | wrong edition'),
    ])
    result,_,_=roles.repair_answer('Who printed the volume?',[],trace(),SimpleNamespace(articles=[]),{},budget)
    assert result[0]['answer_candidate']=='unanswerable'


def test_existing_explanations_are_preserved_without_new_model_calls():
    original=[{'answer_candidate':'The full reason.','sources':['A']}]
    before=deepcopy(original)
    budget,events=scripted([])
    result,_,audit=roles.repair_answer('Why was the history disputed?',original,trace(style='explanation'),None,{},budget)
    assert result==before and not events and audit['stop_reason']=='preserved_seed'


def test_entity_title_matching_handles_biography_order_and_disambiguation():
    assert roles.entity_matches('Wikisource: Biography/Norr, Ada','Ada Norr')
    assert roles.entity_matches('Ada Norr (printer)','Ada Norr')
    assert roles.entity_matches('Ada Norr (printer)','Ada Norr, printer of Westhaven')
    assert not roles.entity_matches('Ada Norr','Nela Norr')
    assert not roles.entity_matches('Henry VII','Henry VIII')


def test_dev_runner_rejects_test_before_loading_files(monkeypatch):
    import evaluate_relations_dev
    monkeypatch.setattr('sys.argv',['evaluate_relations_dev.py','--questions','data/questions_test.jsonl'])
    with pytest.raises(ValueError,match='never tune on test'):evaluate_relations_dev.main()
