# General evidence agent and bridge recovery

The implementation is on `general-agent-bridge-recovery`. The previous 80% dev
checkpoint and the separate two-agent experiment remain intact. This new
version subsequently scored **25% dev EM (5/20)**. It should not replace the
previous checkpoint. See [`runs/general_agent/README.md`](runs/general_agent/README.md)
for the completed evaluation and its structural failures. No generalization
or accuracy improvement is claimed.

`src/general_agent.py` exposes:

```python
answer, trace = answer_question(question, sentence_window_index, config)
```

Inputs are a question, corpus index and configuration. There are no gold,
question-type, split, cached prediction or saved development-plan inputs.
This removes the cached earlier-stage inference used in the previous dev
comparison. It also avoids carrying forward that stage's special-case guards.

## Simplified planning and evidence checks

Every question uses the same question-only structured planner. One to four
steps express required facts, `$S0` dependencies, copied question constraints,
any source attribution, requested date precision and final output IDs.
Independent requested parts have separate outputs. There are no translator,
bishopric, battle, appointment or capture-order templates or special routing.
If both planning responses violate the schema, a logged fallback processes
the unchanged original question as one text task instead of guessing roles.

Each step extracts at most two alternative copied values with exact quotes
and source IDs. Code checks that quotations and values exist in cited observed
passages/titles and that explicit date precision is satisfied. A separate
relation check judges identity, direction, constraints, uncertainty and source
attribution using the actual question and passages. It does not require
particular domain verbs. The final check evaluates every requested output and
its entire dependency chain; code assembles only accepted copied values.

The model is still responsible for semantic support. Exact source matching
does not prove a relation, and the same small model can incorrectly approve
its own extraction. This implementation does not claim to solve that failure.
Named-source title resolution still uses token matching and can miss aliases.
The planner's semantic decomposition is another possible failure point.

## Recovery from failed bridges

1. Try the best evidence-supported value for the current fact.
2. When evidence is missing, issue a focused search and, for bound entity
   dependencies, read their matching articles. Retry the missing relation with
   failure feedback. Repeated queries/reads are tracked and bounded.
3. If a downstream fact or final verification fails, return to a bridge with
   an available alternative identity. Its source quotations are reactivated
   and protected in working memory.
4. Discard bindings from the failed branch and reconstruct the following
   steps under the replacement identity. No descendant binding is reused.
5. If only one bridge candidate was initially available, remaining budget can
   retrieve and extract an alternative while explicitly excluding the tried
   value. Permit at most one alternative attempt overall; otherwise abstain.

Backtracking is deliberately small. It does not launch a committee of answer
agents, perform unbounded exploration, or combine answers from separate trials.
It cannot recover if the planner omits a dependency or extraction never finds
the right candidate. Multiple independent output values are joined with a
semicolon; explanation values remain copied source text.

## Budget and implementation scope

`config.general_agent.json` configures the required
`us.meta.llama3-1-8b-instruct-v1:0` with temperature **0**, overlapping sentence
retrieval, 14 total model calls including format retries, three additional
searches, two entity reads and one alternative attempt. Initial retrieval is
separate from the three repair searches. Evidence is limited to 2,000 active
and 6,000 total observed words; protected premises survive unrelated evictions.

The 50-second budget is cooperative and excludes index startup. Retrieval is
synchronous, so it is not a hard end-to-end latency guarantee. API/structural
failures propagate from inference, except for the explicit planning fallback.
The dev evaluator separately records repeated structural failures as zero-credit
inference errors; it never treats them as correct abstentions. Unsupported
evidence and budget exhaustion are explicit
trace outcomes; the latter yields abstention rather than a guessed answer.
Token usage, failed requests, tool actions, extracted/rejected values,
backtracks and verification outcomes are available in traces.

The old module is imported only for `RoleLedger`, `focused_ids` and
`read_entity`. The new path does not call its templates, routing, lexical role
vetoes or answer-label expansion. Old implementation files, data, scorers,
configurations and run records are byte-identical to their previous versions.
The live endpoint is not switched to an unevaluated system.

## Single-question entry point

```bash
python src/run_general_agent.py \
  --question 'A question supplied by the caller' \
  --embedding-cache-dir /tmp/hw4_sentence_cache \
  --trace /tmp/general-agent-new-question.json
```

This command performs fresh inference if explicitly run; it was **not run**
as part of the initial implementation. It loads only the document corpus, with no dev/test
question-file argument. An optional trace path must be new and is never
overwritten. On a model error, reported API usage is saved before re-raising.

## Verification and next evaluation

At initial implementation, only Python syntax, JSON configuration, static call
references, whitespace and preservation checks were performed. The user later
requested the dev accuracy, and `src/evaluate_general_dev.py` measured all 20
dev questions. **No unit tests, test-set evaluations or individual test-answer
inspection were performed.** Synthetic
regression cases in `tests/test_general_agent.py` are written but not executed,
including novel relations, multiple outputs, bridge replacement with stale
binding invalidation, semantic rejection, date precision and API failures.

Next, verify behavior using synthetic cases and genuinely new development
material before choosing this version for submission. Keep the known test set
out of that adjustment loop. Any future comparison must run the same fresh
question/corpus pipeline and settings for all compared development conditions.
The reported roughly 40% test result is user-provided and was not rerun here.
