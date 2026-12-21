# Step 3 baseline execution

The four baseline files each contain 20 validated rows. Both splits contain
five questions of each type, fixed before generation with seed 42. The source
question sheet, model settings, pipeline components and scorer were unchanged.
All calls used `us.meta.llama3-1-8b-instruct-v1:0` through the CMU AI Gateway.

| Run | Dev EM | Test EM |
| --- | ---: | ---: |
| closed_book | 0.20 | 0.15 |
| baseline_rag | 0.25 | 0.25 |

Full official metrics and false abstention rates are in
`baseline_metrics.json`. The four baseline runs made 80 successful API calls,
with no API failures: 89,952 input tokens and 6,511 output tokens, totaling
96,463 tokens. Per-call metadata is in `baseline_api_usage.jsonl`. This does
not include the access preflight or the extra dev diagnostic request.
Retrieval and cross-encoder reranking used local models and no Gateway calls.

## Dev diagnostic

All baseline RAG outputs abstained. These are the unchanged system's outputs;
the 25% overall score is entirely from unanswerable questions. It should not
be interpreted as successful answering of supported questions.

One additional dev-only request for ID 3 used the same retrieved contexts,
prompt and settings. It returned five consecutive JSON objects instead of a
JSON array. The existing parser requires an array and falls back to five
unanswerable candidates when parsing fails. The diagnostic response is saved
in `dev/baseline_response_diagnostic.json`. It consumed another 2,636 tokens.
Original scored responses were not retained as raw text, so this diagnostic
does not establish the cause of every original abstention. No test diagnostic
requests, parser changes, prompt changes, or scored reruns were made.

## Reproduction and checks

Use the Step 3 instructions in the repository README. For these runs, the
existing retriever first produced `dev/rrf.jsonl` and `test/rrf.jsonl`; generation
then reused those files through the existing closed-book and pipeline functions
with `cross`, `p1`, and `numsources`. Five RAG candidates are requested in one
generation call per question. API usage logging did not change inference.
Outputs were validated before publishing completed run files. The official
scorer was used without modification; the metric, evaluation and Step 3 test
suite passed all 15 tests.

The fixed question splits were submitted to the existing Hugging Face dataset
in [PR #2](https://huggingface.co/datasets/KarthikPk-04/hector-boece-corpus/discussions/2).
Their remote Git blob hashes matched the local files. Dataset-owner merge is
still needed for the files to appear on `main`.
