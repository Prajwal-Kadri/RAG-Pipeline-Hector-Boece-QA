FROM python:3.11-slim

RUN useradd -m -u 1000 user
WORKDIR /app

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/app/.cache/huggingface \
    SENTENCE_INDEX_PT=/app/.cache/sentence_index.pt \
    SENTENCE_INDEX_CACHE_DIR=/app/.cache/embeddings \
    TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1

COPY --chown=user:user requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r /app/requirements.txt

RUN mkdir -p /app/.cache/huggingface && chown -R user:user /app
USER user

RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
    SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); \
    CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2'); \
    CrossEncoder('cross-encoder/nli-deberta-v3-small')"

ENV HF_HUB_OFFLINE=1

COPY --chown=user:user config.json /app/config.json
COPY --chown=user:user app.py /app/app.py
COPY --chown=user:user src/ /app/src/
COPY --chown=user:user data/corpus.csv /app/data/corpus.csv

RUN python -c "import json, torch; from pathlib import Path; import sys; sys.path.insert(0, '/app/src'); \
    import app; from final_pipeline import resolve_final_config; from sentence_windows import build_sentence_index; \
    cfg = resolve_final_config(json.loads(Path('/app/config.json').read_text(encoding='utf-8'))); \
    arts = app._load_articles(cfg); \
    idx = build_sentence_index(arts, cfg, Path('/app/.cache/embeddings')); \
    torch.save({'chunks': idx.chunks, 'units': idx.units, 'vectors': idx.vectors.to(torch.float16).cpu()}, '/app/.cache/sentence_index.pt'); \
    print('Saved sentence_index.pt chunks:', len(idx.chunks))"

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}"]
