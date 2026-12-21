"""Inspect all questions, types, answers, and context formats in hw1/submission.jsonl."""

import json
from pathlib import Path

lines = Path("hw1/submission.jsonl").read_text(encoding="utf-8").splitlines()
print(f"Total rows: {len(lines)}")
for i, line in enumerate(lines, 1):
    d = json.loads(line)
    print(f"[{i:02d}] id={d['id']!r} | type={d['type']!r} | titles={d['title']}")
    print(f"     Q: {d['question']!r}")
    print(f"     A: {d['answers']} | context_lens={[len(c) for c in d['context']]}")
    if d["type"] != "unanswerable":
        for txt, st, ci in zip(d["answers"]["text"], d["answers"]["answer_start"], d["answers"]["context_index"]):
            # Check 1-based vs 0-based
            s1 = d["context"][ci - 1][st - 1 : st - 1 + len(txt)] if 1 <= ci <= len(d["context"]) else None
            print(f"     1-based match={s1 == txt} | C_excerpt={d['context'][ci-1][:120]!r}")
    else:
        print(f"     near-miss C0[:160]={d['context'][0][:160]!r}")
