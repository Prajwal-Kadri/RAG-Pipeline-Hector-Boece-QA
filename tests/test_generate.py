import json

import pytest

import generate


def test_valid_array_preserves_answers_and_deduplicates_sources(monkeypatch):
    raw = json.dumps([{"answer_candidate": "Iodocus Badius", "sources": ["Life [1515]", "Life [1515]"]}])
    monkeypatch.setattr(generate, "call_llm", lambda *args, **kwargs: raw)
    result = generate.generate_candidates("Who printed it?", [], "p1", num_candidates=1)
    assert result == [{"answer_candidate": "Iodocus Badius", "sources": ["Life [1515]"]}]


@pytest.mark.parametrize("fenced", [False, True])
def test_consecutive_objects_preserve_answer_instead_of_false_abstention(monkeypatch, fenced):
    expected = [
        {"answer_candidate": "Iodocus Badius", "sources": ["Life [1515]"]},
        {"answer_candidate": "Lodocus Badius", "sources": ["Biography"]},
        *[{"answer_candidate": "unanswerable", "sources": []} for _ in range(3)],
    ]
    raw = "\n".join(json.dumps(candidate) for candidate in expected)
    if fenced:
        raw = f"```json\n{raw}\n```"
    monkeypatch.setattr(generate, "call_llm", lambda *args, **kwargs: raw)
    assert generate.generate_candidates("Who printed it?", [], "p1") == expected


@pytest.mark.parametrize("raw", [
    "", "[]", "null", "not JSON",
    '[{"answer_candidate": "Badius", "sources": ["Life"]}',
    '{"answer_candidate": "Badius", "sources": ["Life"]} trailing text',
    '[{"answer_candidate": "Badius", "sources": "Life"}]',
    '[{"answer_candidate": "Badius", "sources": [true]}]',
    '[{"answer_candidate": null, "sources": []}]',
    '[{"answer_candidate": true, "sources": []}]',
    '[{"answer_candidate": NaN, "sources": []}]',
    '[{"answer_candidate": "Badius"}]',
    '[{"answer_candidate": "Badius", "sources": ["Life"]}, null]',
])
def test_malformed_responses_raise_instead_of_becoming_unanswerable(monkeypatch, raw):
    calls = []
    def fake_llm(*args, **kwargs):
        calls.append((args, kwargs))
        return raw
    monkeypatch.setattr(generate, "call_llm", fake_llm)
    with pytest.raises(ValueError):
        generate.generate_candidates("Who printed it?", [], "p1")
    assert len(calls) == 2
    assert calls[0] == calls[1]


def test_malformed_response_retries_once_with_identical_prompt(monkeypatch):
    calls = []
    valid = '[{"answer_candidate": "Badius", "sources": ["Life"]}]'
    responses = iter(["malformed", valid])
    def fake_llm(*args, **kwargs):
        calls.append((args, kwargs))
        return next(responses)
    monkeypatch.setattr(generate, "call_llm", fake_llm)
    result = generate.generate_candidates("Who printed it?", [], "p1", num_candidates=1, temperature=0.7)
    assert result == [{"answer_candidate": "Badius", "sources": ["Life"]}]
    assert len(calls) == 2
    assert calls[0] == calls[1]


@pytest.mark.parametrize("number", [60, 60.5])
def test_numeric_answer_becomes_string_without_losing_the_answer(monkeypatch, number):
    raw = json.dumps({"answer_candidate": number, "sources": ["Life"]})
    monkeypatch.setattr(generate, "call_llm", lambda *args, **kwargs: raw)
    result = generate.generate_candidates("How much?", [], "p1", num_candidates=1)
    assert result == [{"answer_candidate": str(number), "sources": ["Life"]}]


def test_explicit_abstentions_and_valid_short_response_keep_existing_policy(monkeypatch):
    raw = json.dumps([
        {"answer_candidate": "UNANSWERABLE", "sources": ["Life"]},
        {"answer_candidate": "Badius", "sources": []},
        {"answer_candidate": "Badius", "sources": ["Life"]},
    ])
    monkeypatch.setattr(generate, "call_llm", lambda *args, **kwargs: raw)
    result = generate.generate_candidates("Who printed it?", [], "p1")
    abstention = {"answer_candidate": "unanswerable", "sources": []}
    assert result == [abstention, abstention, {"answer_candidate": "Badius", "sources": ["Life"]}, abstention, abstention]
