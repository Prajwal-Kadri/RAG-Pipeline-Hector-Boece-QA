"""Print all rows in local/data/questions_review.csv for thorough quality audit."""

import csv

csv.field_size_limit(10 * 1024 * 1024)
with open("local/data/questions_review.csv", encoding="utf-8-sig", newline="") as f:
    for r in csv.DictReader(f):
        print(f"[{int(r['id']):02d}] {r['type']:12s} | {r['titles']}")
        print(f"  Q: {r['question']}")
        print(f"  A: {r['answer']!r} (start={r['answer_start']}, cidx={r['context_index']})")
        ctxs = r["context"].split(" ||| ")
        for i, c in enumerate(ctxs):
            print(f"  C{i} ({len(c)}c): {c[:240]!r} ... {c[-100:]!r}")
