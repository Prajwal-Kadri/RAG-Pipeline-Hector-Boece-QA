"""Question-derived answer contracts and checked, source-backed verifier records."""

from __future__ import annotations

import re

from answer_assembly import locate_span
from evidence_repair import RepairResponseError


MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
DAY = r"(?:[0-3]?\d(?:st|nd|rd|th)?|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|twentieth|twenty[ -](?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)|thirtieth|thirty[ -]first)"
DAY_MONTH = re.compile(rf"\b(?:{DAY}\s+(?:of\s+)?{MONTH}|{MONTH}\s+{DAY})\b", re.I)
YEAR = re.compile(r"\b(?:[1-9]\d{2,3})\b|\b\d{1,2}\s*(?:AD|BC|BCE|CE)\b", re.I)
MEDICAL = re.compile(r"\b(?:died\s+(?:of|from)|death\s+(?:was\s+)?(?:caused\s+by|due\s+to)|cause\s+of\s+(?:his\s+|her\s+)?death\s+(?:was|is)|suffer(?:ed|ing|s)?\s+from|diagnos\w*|ill\s+with|illness|disease|medical\s+condition|infection|cancer|pneumonia|tuberculosis|plague|stroke|fever|gout)\b", re.I)
DECISION = re.compile(r"\b(?:chose|chosen|choose|selected|opted\s+for|preferred|accepted|decided\s+(?:on|to)|elected\s+to)\b", re.I)
NEGATIVE = re.compile(r"\b(?:unknown|unrecorded|not\s+(?:known|recorded|documented|established)|no\s+(?:known|recorded|documented)\b)", re.I)
AGE_ONLY = re.compile(r"^(?:(?:about|approximately|around|aged?|nearly)\s+)*(?:\d{1,3}|(?:ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)|(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[- ](?:one|two|three|four|five|six|seven|eight|nine))?|one hundred(?: and [a-z -]+)?)(?:\s+years?\s+(?:of\s+age|old)|\s+years?)?$", re.I)


def contract_for(question: str, requirement: str, single: bool) -> str:
    """Infer from the question/requirement alone, never from gold/type labels."""
    text = requirement if not single else question + " " + requirement
    if re.search(r"\b(?:medical condition|disease|illness|cause of death|die[ds]? (?:of|from))\b", text, re.I):
        return "medical_condition"
    if re.search(r"\b(?:cho(?:ose|se|sen)|opt(?:ed)?|prefer(?:red)?|select(?:ed)?|accept(?:ed)?)\b", text, re.I):
        return "documented_choice"
    if re.search(r"\bday and month\b", text, re.I):
        return "day_month"
    if re.search(r"\b(?:exact date|what date|which date|on what date)\b", text, re.I):
        return "full_date"
    if re.search(r"\b(?:exact year|what year|which year)\b", text, re.I):
        return "year"
    if re.search(r"\b(?:where|birthplace|location|city|town)\b", text, re.I):
        return "place"
    if re.search(r"\b(?:who|whose|person|author|printer|bishop|painter)\b", text, re.I):
        return "person_or_role"
    return "relation_or_explanation"


def type_failure(contract: str, candidate: str, witness: str, question: str = "") -> str | None:
    """Reject clear category mismatches; semantic proof is still required."""
    if contract == "medical_condition":
        if not MEDICAL.search(witness) or NEGATIVE.search(witness):
            return "A medical condition requires an explicit positive medical/cause-of-death statement; age or death date is insufficient"
        if (re.search(r"\b(?:age[ds]?|years? old|years? of age)\b", candidate, re.I)
                or AGE_ONLY.fullmatch(candidate.strip())) and not MEDICAL.search(candidate):
            return "The candidate gives an age instead of a medical condition"
    elif contract == "documented_choice":
        if not DECISION.search(witness) or NEGATIVE.search(witness):
            return "An offer or alternatives do not document which option the person chose"
    elif contract in ("day_month", "full_date"):
        if not DAY_MONTH.search(candidate):
            return "The answer lacks the requested day and month"
        if contract == "full_date" and not YEAR.search(candidate):
            return "The answer lacks the requested year"
    elif contract == "year" and not YEAR.search(candidate):
        return "The answer lacks a year tied to the requested event"
    return None


def unquote_display(text: str) -> str:
    """Strip one paired display wrapper; the remaining text must still match source."""
    value = text.strip()
    for left, right in [('"','"'), ("'", "'"), ('“','”'), ('‘','’'), ('`','`')]:
        if len(value) > 1 and value.startswith(left) and value.endswith(right):
            return value[len(left):-len(right)].strip()
    return value


def parse_witness_rows(raw: str, required: list[str], ledger, allowed_ids: set[str] | None = None) -> dict:
    """Every supported component needs a valid evidence ID and verbatim quote."""
    text = raw.strip()
    if text.startswith('```') and text.endswith('```'):
        text = '\n'.join(text.splitlines()[1:-1])
    parsed = {identifier: [] for identifier in required}
    for line in text.splitlines():
        line = line.strip().strip('|').strip()
        if not line:
            continue
        if re.fullmatch(r'[| :\-]+', line) or re.match(r'(?:component|requirement|id)\s*\|', line, re.I):
            continue
        parts = [part.strip() for part in line.split('|', 3)]
        if len(parts) == 3 and parts[0].upper() in parsed and parts[1].upper() in ('MISSING','CONTRADICTED','UNSUPPORTED'):
            parts = [parts[0], parts[1], 'NONE', parts[2]]
        if len(parts) == 3 and parts[0].upper() in parsed and parts[1].upper() == 'SUPPORTED':
            # A bad proof for one recognized component must not discard valid
            # witnesses for other components in the same model response.
            parsed[parts[0].upper()].append({'status':'MISSING', 'feedback':'Supported component lacks an evidence ID and quote', 'source_id':None})
            continue
        if len(parts) != 4:
            raise ValueError('Expected component | status | source ID | verbatim quote or missing reason')
        identifier, status, source_id, quote = parts
        identifier, status, source_id = identifier.upper(), status.upper(), source_id.upper().strip('[]')
        if identifier not in parsed or status not in ('SUPPORTED', 'MISSING', 'CONTRADICTED', 'UNSUPPORTED'):
            raise ValueError('Unknown component or unsupported verdict status')
        if status != 'SUPPORTED':
            parsed[identifier].append({'status': 'MISSING', 'feedback': quote, 'source_id': None})
            continue
        if not re.fullmatch(r'E\d+', source_id):
            parsed[identifier].append({'status': 'MISSING', 'feedback': 'Supported verdict lacks a valid evidence ID', 'source_id': None})
            continue
        try:
            item = ledger.get(source_id)
        except ValueError:
            parsed[identifier].append({'status': 'MISSING', 'feedback': 'Supporting source ID does not exist', 'source_id': None})
            continue
        if allowed_ids is not None and source_id not in allowed_ids:
            parsed[identifier].append({'status': 'MISSING', 'feedback': 'Witness is outside the cited observed passage', 'source_id': None})
            continue
        location = None
        for variant in dict.fromkeys((quote, unquote_display(quote), unquote_display(quote).rstrip('.;:'))):
            location = locate_span(item['text'], variant)
            if location is not None:
                break
        if location is None or not quote.strip():
            parsed[identifier].append({'status': 'MISSING', 'feedback': 'Supporting quote is absent from the cited source', 'source_id': None})
            continue
        start, end = location
        parsed[identifier].append({'status': 'SUPPORTED', 'source_id': source_id,
                                   'source_title': item['title'], 'quote': item['text'][start:end],
                                   'start': start, 'end': end})
    if any(not rows for rows in parsed.values()):
        raise ValueError('Every requested component needs an explicit verdict')
    return parsed


def checked_witness_call(prompt: str, required: list[str], ledger, budget, stage: str,
                         allowed_ids: set[str] | None = None) -> dict:
    feedback = ''
    for attempt in range(2):
        raw = budget.call(prompt + feedback, stage)
        try:
            return parse_witness_rows(raw, required, ledger, allowed_ids)
        except ValueError as exc:
            if attempt == 1:
                raise RepairResponseError('Invalid source-backed verifier response after two attempts') from exc
            feedback = '\nPrevious output was invalid: ' + str(exc) + '\nUse the required pipe-separated rows and copy an exact quote.'
