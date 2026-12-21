import json

import pytest

import answer_assembly as assembly


def test_adjacent_retrieved_chunks_are_joined_but_gaps_are_not_filled():
    contexts = [
        {'chunk_id': '11', 'title': 'Rules', 'text': 'second part.'},
        {'chunk_id': '10', 'title': 'Rules', 'text': 'First part and'},
        {'chunk_id': '13', 'title': 'Rules', 'text': 'Separate passage.'},
    ]
    chains = assembly.passage_chains(contexts)
    assert chains[0]['text'] == 'First part and second part.'
    assert chains[1]['text'] == 'Separate passage.'
    assert chains[0]['source_chunk_ids'] == ['10', '11']


def test_grounding_restores_source_whitespace_case_and_quotes():
    text = 'Hector’s  friendship\nwas valued.'
    start, end = assembly.locate_span(text, "hector's friendship was valued")
    assert text[start:end] == 'Hector’s  friendship\nwas valued'
    assert assembly.locate_span(text, 'an invented fact') is None


def test_span_grounding_does_not_match_a_digit_inside_an_unrelated_year():
    assert assembly.locate_span('The year was 1894.', '9') is None
    text = 'In 1894 there were 9 copies.'
    start, end = assembly.locate_span(text, '9')
    assert text[start:end] == '9'
    assert start == text.index('9 copies')


def test_plain_extraction_rows_keep_unescaped_quotes_in_source_text():
    evidence = assembly.parse_extraction_response('R0 | C0 | He published "Lives" in Paris.')
    assert evidence == [{'requirement_id': 'R0', 'context_id': 'C0', 'span': 'He published "Lives" in Paris.'}]


def test_table_extraction_and_explicit_unsupported_rows():
    raw = '| Requirement | Context | Span |\n|---|---|---|\n| R0 | C0 | a gown |\n| R1 | NONE | unsupported |'
    assert assembly.parse_extraction_response(raw) == [{'requirement_id':'R0','context_id':'C0','span':'a gown'}]
    assert assembly.parse_extraction_response('R0 | NONE | unsupported') == []


def test_multi_part_answer_assembly_keeps_all_parts_and_original_connecting_text():
    text = 'They could leave only with permission. They wore one gown and ate a piece of bread.'
    chains = [{'title': 'Rules', 'text': text, 'context_id': 'C0'}]
    plan = {'answer_style': 'explanation', 'requirements': ['movement', 'clothing', 'food']}
    evidence = [
        {'requirement_id': 'R0', 'context_id': 'C0', 'span': 'only with permission'},
        {'requirement_id': 'R1', 'context_id': 'C0', 'span': 'one gown'},
        {'requirement_id': 'R2', 'context_id': 'C0', 'span': 'a piece of bread'},
    ]
    candidates, trace = assembly.assemble_evidence(plan, chains, evidence)
    assert candidates == [{'answer_candidate': text, 'sources': ['Rules']}]
    assert trace['missing_requirements'] == []


def test_short_answer_remains_a_span_instead_of_becoming_a_whole_passage():
    plan = {'answer_style': 'short_span', 'requirements': ['quantity and unit']}
    chains = [{'title': 'Edition', 'text': 'The edition consisted of sixty copies in 1825.'}]
    candidates, _ = assembly.assemble_evidence(plan, chains, [
        {'requirement_id': 'R0', 'context_id': 'C0', 'span': 'sixty copies'}])
    assert candidates[0]['answer_candidate'] == 'sixty copies'


def test_unsupported_span_or_missing_component_is_recorded_and_abstains():
    plan = {'answer_style': 'explanation', 'requirements': ['movement', 'food']}
    chains = [{'title': 'Rules', 'text': 'They needed permission to leave.'}]
    candidates, trace = assembly.assemble_evidence(plan, chains, [
        {'requirement_id': 'R0', 'context_id': 'C0', 'span': 'permission to leave'},
        {'requirement_id': 'R1', 'context_id': 'C0', 'span': 'They ate cake.'}])
    assert candidates == [{'answer_candidate': 'unanswerable', 'sources': []}]
    assert trace['missing_requirements'] == ['R1']
    assert trace['rejected_evidence'][0]['reason'] == 'span not present in retrieved context'


def test_unknown_evidence_references_cannot_supply_an_answer():
    plan = {'answer_style': 'short_span', 'requirements': ['printer']}
    candidates, trace = assembly.assemble_evidence(plan, [{'title': 'Life', 'text': 'Badius printed it.'}], [
        {'requirement_id': 'R0', 'context_id': 'C99', 'span': 'Badius'}])
    assert candidates[0]['answer_candidate'] == 'unanswerable'
    assert trace['rejected_evidence']


def test_single_fact_question_does_not_turn_given_conditions_into_answer_parts(monkeypatch):
    def llm(*args, **kwargs):
        raise AssertionError('Single-fact questions must not make a planning call')
    monkeypatch.setattr(assembly, 'call_llm', llm)
    question = 'In 1522, who printed the book in Paris?'
    plan = assembly.plan_requirements(question, {})
    assert plan == {'answer_style': 'short_span', 'requirements': [question]}


def test_descriptive_planner_uses_only_question_and_ignores_style_synonyms(monkeypatch):
    prompts = []
    def llm(prompt, **kwargs):
        prompts.append(prompt)
        return '{"answer_style":"description","requirements":["movement","clothing","food"]}'
    monkeypatch.setattr(assembly, 'call_llm', llm)
    question = 'How were movements, clothing and food regulated?'
    plan = assembly.plan_requirements(question, {})
    assert plan == {'answer_style': 'explanation', 'requirements': ['movement','clothing','food']}
    assert question in prompts[0]
    assert 'Passages:' not in prompts[0]


def test_why_requires_a_reason_without_decomposing_given_date(monkeypatch):
    monkeypatch.setattr(assembly, 'call_llm', lambda *args, **kwargs: pytest.fail('Unexpected planning call'))
    question = 'Why was the appointment supposed to happen after 1534?'
    assert assembly.plan_requirements(question, {}) == {'answer_style': 'explanation', 'requirements': [question]}


def test_malformed_extraction_retries_then_raises_without_fake_abstention(monkeypatch):
    calls = []
    def llm(prompt, **kwargs):
        calls.append(prompt)
        return 'malformed JSON'
    monkeypatch.setattr(assembly, 'call_llm', llm)
    with pytest.raises(ValueError, match='after two attempts'):
        assembly.extract_spans('Who?', {'answer_style': 'short_span', 'requirements': ['name']}, [], {})
    assert len(calls) == 2


def test_numeric_context_and_requirement_references_are_supported():
    plan = {'answer_style': 'short_span', 'requirements': ['date']}
    chains = [{'title': 'Battle', 'text': 'It happened on 11 August 1332.'}]
    candidates, _ = assembly.assemble_evidence(plan, chains, [
        {'requirement_id': 0, 'context_id': 0, 'span': '11 August 1332'}])
    assert candidates[0]['answer_candidate'] == '11 August 1332'


def test_year_fragment_is_completed_to_requested_exact_source_date():
    plan = {'answer_style': 'short_span', 'requirements': ['exact date'], 'date_granularity': 'day_month_year'}
    chains = [{'title': 'Battle', 'text': 'It happened on 11 August 1332.'}]
    candidates, _ = assembly.assemble_evidence(plan, chains, [
        {'requirement_id': 'R0', 'context_id': 'C0', 'span': '1332'}])
    assert candidates[0]['answer_candidate'] == '11 August 1332'


def test_known_year_cannot_supply_unknown_birth_day_and_month():
    plan = {'answer_style': 'short_span', 'requirements': ['birth day and month'], 'date_granularity': 'day_month'}
    candidates, trace = assembly.assemble_evidence(plan, [{'title': 'Life', 'text': 'He was born around 1465.'}], [
        {'requirement_id': 'R0', 'context_id': 'C0', 'span': '1465'}])
    assert candidates[0]['answer_candidate'] == 'unanswerable'
    assert trace['rejected_evidence'][0]['reason'].startswith('requested date precision')


def test_quantity_unit_is_restored_only_when_adjacent_in_retrieved_source():
    plan = {'answer_style': 'short_span', 'requirements': ['copy count'], 'quantity_unit': 'copies'}
    candidates, _ = assembly.assemble_evidence(plan, [{'title': 'Edition', 'text': 'They printed sixty copies.'}], [
        {'requirement_id': 'R0', 'context_id': 'C0', 'span': 'sixty'}])
    assert candidates[0]['answer_candidate'] == 'sixty copies'
