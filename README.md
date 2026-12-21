# Hector Boece RAG QA — End-to-End Multi-Hop Question Answering

An end-to-end **Retrieval-Augmented Question Answering (RAG)** system built over a curated 350-document historical corpus on **Hector Boece (c. 1465–1536)**, first Principal of King's College, Aberdeen. Combines **hybrid BM25 + dense retrieval**, **reciprocal rank fusion**, **cross-encoder reranking**, **bounded multi-hop retrieval**, **extractive generation with grounded citations**, and **NLI-based abstention**.

- **Dataset (Hugging Face):** [KarthikPk-04/hector-boece-corpus](https://huggingface.co/datasets/KarthikPk-04/hector-boece-corpus)
- **Live Demo & API:** [hector-boece-qa-181939995266.us-central1.run.app](https://hector-boece-qa-181939995266.us-central1.run.app)
- **Authors:** [Prajwal Kadri](https://github.com/Prajwal-Kadri) & [Karthik Prakash](https://github.com/kart2004)

---

## Results (Held-Out Test Split, *n* = 20)

| Method | Overall EM | Factoid | Complex | Multi-Hop | Unanswerable | Source Prec. | Source Recall | False Abstain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Closed-Book LLM | 0.15 | 0.00 | 0.00 | 0.00 | 0.60 | 0.00 | 0.00 | 0.07 |
| Baseline RAG | 0.25 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 | 1.00 |
| Multi-Hop Only | 0.35 | 0.60 | 0.20 | 0.00 | 0.60 | 0.47 | 0.63 | 0.00 |
| Abstention Only | 0.35 | 0.40 | 0.00 | 0.00 | 1.00 | 0.14 | 0.37 | 0.27 |
| Citation Only | 0.35 | 0.60 | 0.20 | 0.00 | 0.60 | 0.52 | 0.67 | 0.00 |
| **Final System** | **0.70** | **1.00** | **0.20** | **0.60** | **1.00** | **0.63** | **0.70** | **0.07** |

*Leave-one-out ablations on test:* removing multi-hop drops EM from **0.70 → 0.65** (multi-hop 0.60 → 0.40); removing abstention verification drops EM **0.70 → 0.65** (source precision 0.63 → 0.55); removing citation validation drops source precision from **0.63 → 0.15**. On the dev split (*n* = 20), the final system achieves **0.65 EM** vs. 0.20 closed-book and 0.25 baseline RAG.

---

## Architecture

1. **Hybrid Retrieval (`src/retrieve_rrf.py`, `src/sentence_windows.py`)**  
   Sparse BM25 + dense `all-MiniLM-L6-v2` embeddings fused via **Reciprocal Rank Fusion** (`candidate_k=100`, widened rerank pool `pool_k >= 40`) over title-prepended overlapping ~100-word sentence windows merged within a 1,000-word budget.
2. **Cross-Encoder Reranking (`src/context_rerank.py`)**  
   Top retrieved windows are re-ranked with `ms-marco-MiniLM-L-6-v2`.
3. **Bounded Multi-Hop Pipeline (`src/final_pipeline.py`, `src/robust_pipeline.py`)**  
   Named-article scanning + iterative multi-hop expansion (`Bridge:` + `QUERY:` with `ArticleLinks` fallback and round-robin query-interleaved reranking).
4. **Extractive Generation & Grounding**  
   `temperature=0` generation (`us.meta.llama3-1-8b-instruct-v1:0`) with numbered citations (`[1]`, `[2]`), post-generation span alignment, and conservative NLI (`nli-deberta-v3-small`) + groundedness abstention verification and corpus-title citation validation.

---

## API & Quickstart

### Query the Live Service
```bash
curl -G "https://hector-boece-qa-181939995266.us-central1.run.app/answer" \
  --data-urlencode "question=When was the precept given that granted Hector Boece an annual pension of £50 Scots?"
```

- `GET /` — Interactive Web UI
- `GET /health` — Corpus count (`350`), initialization status, and gateway readiness
- `GET /answer?question=...` — Returns `{"answer_candidate": "...", "sources": [...]}`

### Run Locally
```bash
pip install -r requirements.txt
export CMU_AI_GATEWAY_API_KEY="your-key"   # or place in .env
uvicorn app:app --host 0.0.0.0 --port 7860
```

Docker / Cloud Run configs (`Dockerfile`, `railway.toml`, `render.yaml`) expose `${PORT:-7860}`, pre-download the Hugging Face retrieval/reranking/NLI models, and pre-build the sentence-window index cache at `/app/.cache/sentence_index.pt`.

---

## Reproducing Evaluations

```bash
# Run unit tests (metrics, schema, app)
python -m pytest tests/test_metrics.py tests/test_app.py -q

# Re-run baselines, ablations, and final evaluation
python src/run_step3_baselines.py --config config.json --dev-questions data/questions_dev.jsonl --test-questions data/questions_test.jsonl --runs-dir runs
python src/evaluate_step4_dev.py
python src/evaluate_improvements_dev.py --embedding-cache-dir .cache/embeddings
python src/run_step6_final.py --split both --embedding-cache-dir .cache/embeddings

# Print summary metrics and validate run outputs
python src/summarize_runs.py
python src/eval_generation.py --validate data/questions_test.jsonl runs/test/final.jsonl
```

---

## Repository Structure

```text
├── app.py                   # FastAPI server & Web UI
├── config.json              # Model, retrieval, reranking & generation config
├── Dockerfile               # Container build with pre-cached models & index
├── data/                    # Corpus manifest & fixed dev/test splits (seed=42)
├── docs/METHODOLOGY.md      # Detailed pipeline & evaluation methodology
├── runs/
│   ├── dev/, test/          # Final & ablation prediction outputs
│   └── all_metrics_summary.json
├── src/                     # Retrieval, multi-hop, NLI verification & eval code
└── tests/                   # Unit tests for metrics, schema, app & pipeline
```
