# Bounded retrieval and candidate preservation

This change addresses controller complexity, answer-erasing verification and
question-specific development rules. Initial validation used only synthetic
checks. At the user's subsequent request, one frozen fresh dev run scored
**25% EM (5/20)**, including two inference failures. Local NLI warmup failed,
so this measured the documented fallback without NLI scoring. No policy or
prompt was tuned against that result. **This version should not be promoted.**
See [`runs/robust_frozen_dev/README.md`](runs/robust_frozen_dev/README.md).
The supplied held-out examples were not copied into implementation rules,
prompts or synthetic fixtures. No test data/results were opened or evaluated.

## Runtime path

`answer_final_question` now defaults to the `robust` engine implemented in
`src/robust_pipeline.py`. The public `stepwise_multihop.repair_missing_answer`
entry point delegates to the same engine, while preserving positive upstream
answers immediately. The addon ignores the older answer-plan argument. These
changes apply to the local application entry points; no remote deployment was
performed.

The default path does not run typed repair, relation templates, role planners,
custom action rows or chains of model-verifier verdicts. Llama performs one
task per request: answer the full question in natural language, citing numbered
source passages. A malformed citation can receive one request-wide format retry.
No model-generated exact quotations, named roles, dependency IDs or plans are
required. Multi-part text remains intact when citations are parsed.

The original extraction/assembly and earlier repair implementations are kept
for reproduction; the new default changes how answers are generated. It does
not establish that earlier complex-question accuracy is preserved. Set
`config['final_engine'] = 'legacy'` to select the older pipeline/controller
explicitly. Runtime configuration otherwise comes from the ordinary root
configuration, never a saved development run.

## Bounded multi-hop retrieval

The controller runs in code rather than asking the small model to manage a
multi-step investigation:

1. Retrieve initial sentence-window evidence.
2. Build source links from literal article-title/name mentions in those
   passages. Aliases come from the caller's corpus titles, including reversed
   comma-separated names; ambiguous single-token aliases are not followed.
   No question IDs, topic templates or factual answer constants are used.
3. Rank a bounded shortlist of source-linked articles, then read focused
   passages from up to two articles per round. Preserve parent evidence IDs
   so the final citation set can include intermediate premises.
4. Ask the same ordinary answer question against the expanded evidence.
5. Stop after at most two expansion rounds, when no new article links exist,
   when retrieval adds no evidence, or when the request budget is exhausted.

Limits are fixed engineering settings, not selected against benchmark scores:
three ordinary answer calls plus at most one citation-format retry, 16
candidates per reranking batch, two passages per article, 2,000 active evidence
words and 6,000 total observed words. A cooperative 52-second request budget
bounds later work; synchronous local inference/retrieval is not a hard real-time
guarantee. Article reads are deduplicated. Reaching a limit returns the best
retained candidate instead of automatically forcing abstention.

## Candidate preservation and abstention

Each valid positive answer is stored with its observed source IDs, transitive
parent evidence and a fixed assessment score. Later candidates can improve the
selection; a later abstention, malformed response, timeout, optional-classifier
failure, expansion failure or exhausted budget cannot delete that stored answer.
The stepwise addon also treats repair failure as atomic and returns the prior
upstream response with an explicit diagnostic.

Verification is reduced to one local NLI signal. Low entailment/neutrality is
uncertainty, not an automatic abstention veto. NLI support ranks candidates;
only strong contradiction (at least 0.95) together with very low entailment
(at most 0.05) can reject a new candidate when the abstention capability is on.
These thresholds were not tuned in this change. Citations must still refer to
observed source passages, and supplied corpus-title constraints are enforced.
Explicit model abstention and genuinely empty retrieval still produce
`unanswerable`; the change does not disable abstention globally.

If all generation attempts fail or have unusable formatting, fresh inference
raises an operational error rather than manufacturing an unanswerable prediction.
The API now returns HTTP 503 for such failures. Optional repair retains its
upstream response instead. The local classifier is warmed during application
initialization, outside question deadlines; if unavailable, the application
records that state and retains the cited-answer path without repeatedly trying
a cold model during requests.

Valid citations and literal source links are not proof of semantic correctness.
NLI can be miscalibrated, especially for short answers or combined evidence.
Softening verification can increase false positives; preserving a candidate
can also preserve a wrong earlier answer. Literal name links can miss aliases
or choose irrelevant relationships. These are material risks requiring fresh
accuracy evaluation, not claims resolved by passing unit checks.

## Reducing development overfitting

The new default uses one policy across question wording and question types.
It does not load saved answer plans, cached predictions, evaluation-run
configurations, gold contexts, gold answers or dataset type labels. It does
not use domain-specific role regexes or examples drawn from the question bank.
Generation uses required Llama 3.1 8B at temperature 0 in the final pipeline;
the addon respects the caller-provided model budget and caps it to four new
calls. Prior generation/repair settings are used only in explicit legacy mode.

This does not undo previous exposure to dev or held-out feedback. It removes
specific mechanisms that encouraged overfitting and freezes a simpler candidate.
No claim of improved generalization follows from this change. The next accuracy
evaluation should use genuinely fresh, independently prepared validation
material; the existing held-out set must stay out of implementation decisions.
Reshuffling previously inspected questions would not restore independence.

The scorer, answer spelling, gold annotations, corpus and question splits were
not changed. Output canonicalization or grader changes are outside this scope.

## Verification

Run only the new standalone synthetic suite:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  python tests/test_robust_pipeline.py
```

**38 synthetic checks passed**, with no network/model calls or project question
files. They cover two-hop source-linked retrieval, stagnation and work limits,
candidate retention after abstention/errors/budget expiry, soft uncertainty,
clear contradiction, citation validation, multi-part text preservation,
provenance, explicit legacy opt-in, no evaluation-file access, model warmup,
public addon compatibility and HTTP error handling. Endpoint/addon checks
compile only the relevant functions and inject fake services. Existing identity-
controller unit cases now target the explicitly retained legacy function;
they were not run as part of the new standalone suite.

These are control-flow and interface tests, not answer-accuracy or live model
behavior tests. The later requested dev measurement is reported separately;
no test result files were opened or scored. Prior artifacts are retained; only
byte hashes were used to verify preservation. The implementation was pushed
to its separate branch at the user's request. No public deployment occurred.
