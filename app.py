from __future__ import annotations

from contextlib import asynccontextmanager
import csv
import json
import os
from pathlib import Path
import sys
import threading

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from llm_client import _load_env_fallback
from metrics import normalize_answer

csv.field_size_limit(10 * 1024 * 1024)

_STATE: dict = {
    "ready": False,
    "config": None,
    "retriever": None,
    "valid_titles": set(),
    "corpus_docs": 0,
    "answer_fn": None,
}
_INIT_LOCK = threading.Lock()


def _load_articles(config: dict) -> list[dict]:
    csv_path = ROOT / "data" / "corpus.csv"
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            return [
                {"title": r["title"], "pageid": int(r["pageid"]), "text": r["text"]}
                for r in csv.DictReader(f)
            ]
    from datasets import load_dataset

    ds = load_dataset(config["corpus_dataset"], split="train")
    return [{"title": r["title"], "pageid": int(r["pageid"]), "text": r["text"]} for r in ds]


def _load_or_build_retriever(articles: list[dict], config: dict):
    from retrieve_rrf import build_retriever

    cache_path = Path(os.environ.get("CORPUS_INDEX_CACHE", "/app/.cache/corpus_index.pt"))
    if cache_path.exists():
        import torch
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer

        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        chunk_set = payload["chunk_set"]
        context_vector = payload["context_vector"].to(torch.float32)
        tokenized_chunks = [chunk["text"].split() for chunk in chunk_set]
        bm25 = BM25Okapi(tokenized_chunks)
        dense_encoder = SentenceTransformer(config["rrf"]["dense_model_name"], device="cpu")
        return chunk_set, bm25, dense_encoder, context_vector
    return build_retriever(articles, config)


def _load_or_build_sentence_index(articles: list[dict], config: dict):
    from context_rerank import DEVICE, get_bi_encoder
    from rank_bm25 import BM25Okapi
    from sentence_windows import SentenceWindowIndex, bm25_tokens, build_sentence_index

    pt_path = Path(os.environ.get("SENTENCE_INDEX_PT", "/app/.cache/sentence_index.pt"))
    if pt_path.exists():
        import torch

        payload = torch.load(pt_path, map_location="cpu", weights_only=False)
        chunks = payload["chunks"]
        units = payload["units"]
        vectors = payload["vectors"].to(device=DEVICE, dtype=torch.float32)
        texts = [c["title"] + "\n" + c["text"] for c in chunks]
        bm25 = BM25Okapi([bm25_tokens(text) for text in texts])
        encoder = get_bi_encoder(config["rrf"]["dense_model_name"])
        return SentenceWindowIndex(articles, chunks, units, encoder, vectors, bm25, config)
    cache_dir = Path(os.environ.get("SENTENCE_INDEX_CACHE_DIR", str(ROOT / ".cache" / "embeddings")))
    return build_sentence_index(articles, config, cache_dir)


def ensure_initialized() -> None:
    if _STATE["ready"]:
        return
    with _INIT_LOCK:
        if _STATE["ready"]:
            return
        import time
        from context_rerank import get_cross_encoder
        from final_pipeline import answer_final_question, resolve_final_config

        t0 = time.time()
        base_config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        config = resolve_final_config(base_config)
        articles = _load_articles(config)
        print(f"[init] loaded {len(articles)} articles in {time.time() - t0:.2f}s", flush=True)
        retriever = _load_or_build_sentence_index(articles, config)
        print(f"[init] index ready ({len(retriever.chunks)} windows) in {time.time() - t0:.2f}s", flush=True)
        get_cross_encoder(config["cross_encoder"]["model_name"])
        if config["final_engine"] == "robust":
            from robust_pipeline import warm_robust_models
            if not warm_robust_models(config):
                print("[init] optional evidence classifier unavailable; preserving cited-answer path", flush=True)
        _STATE["config"] = config
        _STATE["retriever"] = retriever
        _STATE["valid_titles"] = {a["title"] for a in articles}
        _STATE["corpus_docs"] = len(articles)
        _STATE["answer_fn"] = answer_final_question
        _STATE["ready"] = True
        print(f"[init] fully ready in {time.time() - t0:.2f}s", flush=True)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_initialized()
    yield


app = FastAPI(title="Hector Boece QA", lifespan=lifespan)

MINIMAL_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Hector Boece QA</title>
  <style>
    :root {
      --bg: #f8fafc;
      --card: #ffffff;
      --ink: #0f172a;
      --muted: #475569;
      --border: #e2e8f0;
      --accent: #1d4ed8;
      --accent-hover: #1e40af;
      --chip-bg: #f1f5f9;
      --badge-ok-bg: #dcfce7;
      --badge-ok-ink: #166534;
      --badge-un-bg: #fef3c7;
      --badge-un-ink: #92400e;
      --src-bg: #eff6ff;
      --src-ink: #1e3a8a;
      --shadow: 0 4px 20px rgba(15, 23, 42, 0.06);
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #0b1120;
        --card: #111827;
        --ink: #f1f5f9;
        --muted: #94a3b8;
        --border: #1e293b;
        --accent: #3b82f6;
        --accent-hover: #2563eb;
        --chip-bg: #1e293b;
        --badge-ok-bg: #064e3b;
        --badge-ok-ink: #6ee7b7;
        --badge-un-bg: #78350f;
        --badge-un-ink: #fcd34d;
        --src-bg: #1e3a8a44;
        --src-ink: #93c5fd;
        --shadow: 0 4px 24px rgba(0, 0, 0, 0.35);
      }
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      background: var(--bg);
      color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      line-height: 1.55;
      padding: 40px 18px;
    }
    .container { max-width: 780px; margin: 0 auto; }
    header { margin-bottom: 24px; }
    .eyebrow {
      display: inline-block;
      font-size: 0.75rem;
      font-weight: 600;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      color: var(--accent);
      margin-bottom: 6px;
    }
    h1 {
      font-family: Georgia, "Times New Roman", serif;
      font-size: 2rem;
      line-height: 1.2;
      margin: 0 0 8px 0;
    }
    .sub { color: var(--muted); font-size: 0.95rem; margin: 0; }
    .search-box {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
      box-shadow: var(--shadow);
      margin-bottom: 16px;
    }
    form { display: flex; gap: 10px; }
    input[type="text"] {
      flex: 1;
      padding: 11px 14px;
      font-size: 0.98rem;
      color: var(--ink);
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      outline: none;
    }
    input[type="text"]:focus { border-color: var(--accent); }
    button[type="submit"] {
      padding: 11px 20px;
      font-size: 0.95rem;
      font-weight: 600;
      border: 0;
      border-radius: 8px;
      background: var(--accent);
      color: #fff;
      cursor: pointer;
      white-space: nowrap;
    }
    button[type="submit"]:hover { background: var(--accent-hover); }
    button:disabled { opacity: 0.6; cursor: wait; }
    .samples-label {
      font-size: 0.78rem;
      color: var(--muted);
      margin: 12px 0 6px 0;
    }
    .samples { display: flex; flex-wrap: wrap; gap: 8px; }
    .chip {
      font-size: 0.81rem;
      padding: 5px 11px;
      border: 1px solid var(--border);
      border-radius: 999px;
      background: var(--chip-bg);
      color: var(--ink);
      cursor: pointer;
    }
    .chip:hover { border-color: var(--accent); }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
      box-shadow: var(--shadow);
      display: none;
    }
    .card-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 10px;
      gap: 8px;
    }
    .label {
      font-size: 0.74rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
    }
    .badge {
      font-size: 0.74rem;
      font-weight: 600;
      padding: 2px 9px;
      border-radius: 999px;
    }
    .badge-ok { background: var(--badge-ok-bg); color: var(--badge-ok-ink); }
    .badge-un { background: var(--badge-un-bg); color: var(--badge-un-ink); }
    .answer {
      font-size: 1.08rem;
      font-weight: 500;
      margin-bottom: 18px;
      white-space: pre-wrap;
    }
    .unans { color: var(--badge-un-ink); font-weight: 600; }
    .sources-wrap { padding-top: 14px; border-top: 1px solid var(--border); }
    .sources { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 8px; }
    .src {
      font-size: 0.83rem;
      padding: 4px 10px;
      border-radius: 6px;
      background: var(--src-bg);
      color: var(--src-ink);
      border: 1px solid var(--border);
    }
    .meta { margin-top: 14px; font-size: 0.8rem; color: var(--muted); }
    .loading { color: var(--muted); font-style: italic; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="eyebrow">Historical Corpus Archive · 350 Documents</div>
      <h1>Hector Boece QA</h1>
      <p class="sub">Retrieval-augmented question answering grounded in historical biographies, chronicles, and university records for Hector Boece (1465–1536).</p>
    </header>

    <div class="search-box">
      <form id="qa-form">
        <input id="q" type="text" placeholder="Ask a factual, explanatory, or multi-hop question about Hector Boece..." autocomplete="off" />
        <button id="btn" type="submit">Ask</button>
      </form>
      <div class="samples-label">Try a sample question:</div>
      <div class="samples">
        <button class="chip" type="button" data-q="When was the precept given that granted Hector Boece an annual pension of £50 Scots?">Factoid: Pension precept</button>
        <button class="chip" type="button" data-q="Since Rector was the member of the college, how was the annual Visitation of King's College conducted?">Complex: College Visitation</button>
        <button class="chip" type="button" data-q="Why was the second son of the Parisian printer who printed Hector Boece's Lives of the Bishops forced to flee to Geneva in 1549?">Multi-hop: Printer's son</button>
        <button class="chip" type="button" data-q="Totally how many letters did Desiderius Erasmus and Hector Boece exchange over their lifetimes?">Unanswerable check</button>
      </div>
    </div>

    <div id="result" class="card">
      <div class="card-header">
        <span class="label">Answer</span>
        <span id="status-badge" class="badge"></span>
      </div>
      <div id="answer" class="answer"></div>
      <div class="sources-wrap">
        <div class="label" id="sources-label">Cited Sources</div>
        <div id="sources" class="sources"></div>
      </div>
      <div id="meta" class="meta"></div>
    </div>
  </div>

  <script>
    const form = document.getElementById("qa-form");
    const input = document.getElementById("q");
    const btn = document.getElementById("btn");
    const card = document.getElementById("result");
    const badgeEl = document.getElementById("status-badge");
    const ansEl = document.getElementById("answer");
    const srcLabelEl = document.getElementById("sources-label");
    const srcEl = document.getElementById("sources");
    const metaEl = document.getElementById("meta");

    async function ask(question) {
      if (!question.trim()) return;
      btn.disabled = true;
      btn.textContent = "Searching...";
      card.style.display = "block";
      badgeEl.textContent = "Retrieving";
      badgeEl.className = "badge";
      ansEl.textContent = "Searching historical passages and verifying citations...";
      ansEl.className = "answer loading";
      srcEl.innerHTML = "";
      metaEl.textContent = "";

      const t0 = performance.now();
      try {
        const res = await fetch("/answer?question=" + encodeURIComponent(question));
        const data = await res.json();
        const secs = ((performance.now() - t0) / 1000).toFixed(2);
        if (!res.ok) {
          badgeEl.textContent = "Error";
          badgeEl.className = "badge badge-un";
          ansEl.textContent = data.error || "Request failed";
          ansEl.className = "answer unans";
          srcLabelEl.textContent = "Cited Sources";
          metaEl.textContent = "HTTP " + res.status;
          return;
        }
        const isUnans = data.answer_candidate === "unanswerable";
        badgeEl.textContent = isUnans ? "Abstained" : "Grounded";
        badgeEl.className = isUnans ? "badge badge-un" : "badge badge-ok";
        ansEl.textContent = data.answer_candidate;
        ansEl.className = isUnans ? "answer unans" : "answer";
        srcEl.innerHTML = "";
        const srcs = data.sources || [];
        srcLabelEl.textContent = srcs.length ? ("Cited Sources (" + srcs.length + ")") : "Cited Sources";
        if (srcs.length) {
          srcs.forEach(s => {
            const span = document.createElement("span");
            span.className = "src";
            span.textContent = s;
            srcEl.appendChild(span);
          });
        } else {
          const span = document.createElement("span");
          span.className = "src";
          span.textContent = "None";
          srcEl.appendChild(span);
        }
        metaEl.textContent = "Answered in " + secs + "s";
      } catch (err) {
        badgeEl.textContent = "Error";
        badgeEl.className = "badge badge-un";
        ansEl.textContent = "Network error";
        ansEl.className = "answer unans";
        srcEl.innerHTML = "";
        metaEl.textContent = String(err);
      } finally {
        btn.disabled = false;
        btn.textContent = "Ask";
      }
    }

    form.addEventListener("submit", (e) => { e.preventDefault(); ask(input.value); });
    document.querySelectorAll(".chip").forEach(chip => {
      chip.addEventListener("click", () => { input.value = chip.dataset.q; ask(chip.dataset.q); });
    });
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(MINIMAL_HTML)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "ready": _STATE["ready"],
        "corpus_docs": _STATE["corpus_docs"],
        "has_gateway_key": bool(_load_env_fallback("CMU_AI_GATEWAY_API_KEY")),
    }


@app.get("/answer")
def answer(question: str = Query(default="")):
    cleaned = " ".join(question.split()).strip()[:1000]
    if not cleaned:
        return {"answer_candidate": "unanswerable", "sources": []}

    ensure_initialized()
    if not _load_env_fallback("CMU_AI_GATEWAY_API_KEY"):
        return JSONResponse(status_code=503, content={"error": "CMU_AI_GATEWAY_API_KEY secret is not configured"})

    answer_fn = _STATE.get("answer_fn")
    if answer_fn is None:
        from final_pipeline import answer_final_question
        answer_fn = answer_final_question

    import time, traceback
    t0 = time.time()
    try:
        result = answer_fn(
            question=cleaned,
            config=_STATE["config"],
            retriever=_STATE["retriever"],
            valid_titles=_STATE["valid_titles"],
            use_multihop=True,
            use_abstain=True,
            use_cite=True,
        )
        candidates = result[0]
    except Exception:
        traceback.print_exc()
        return JSONResponse(status_code=503, content={"error": "Answer generation is temporarily unavailable"})

    top = candidates[0] if candidates else {"answer_candidate": "unanswerable", "sources": []}
    ans = top.get("answer_candidate", "").strip()
    print(f"/answer dt={time.time() - t0:.2f}s ans={ans[:60]!r}", flush=True)
    if not ans or normalize_answer(ans) == "unanswerable":
        return {"answer_candidate": "unanswerable", "sources": []}

    valid = _STATE["valid_titles"]
    sources = []
    for s in top.get("sources", []):
        if isinstance(s, str) and s in valid and s not in sources:
            sources.append(s)

    return {"answer_candidate": ans, "sources": sources}
