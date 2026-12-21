from __future__ import annotations

import os
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi

SPACE_NAME = "hector-boece-qa"

SPACE_README = """---
title: Hector Boece QA
emoji: 📚
colorFrom: blue
colorTo: slate
sdk: docker
app_port: 7860
---

# Hector Boece QA

Public endpoint (`GET /answer?question=...`) and minimal web UI for 11-697 HW4.
"""

RUNTIME_SRC_FILES = [
    "answer_rerank.py",
    "context_rerank.py",
    "eval_generation.py",
    "generate.py",
    "llm_client.py",
    "metrics.py",
    "pipeline.py",
    "prompts.py",
    "retrieve_rrf.py",
]


def load_env_var(name: str, env_path: Path = Path(".env")) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line.startswith(f"{name}="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    return None


def main() -> None:
    token = load_env_var("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not found in environment or .env")

    api = HfApi(token=token)
    user = api.whoami()["name"]
    repo_id = f"{user}/{SPACE_NAME}"

    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="docker",
        private=False,
        exist_ok=True,
    )

    gateway_key = load_env_var("CMU_AI_GATEWAY_API_KEY")
    if gateway_key:
        api.add_space_secret(repo_id=repo_id, key="CMU_AI_GATEWAY_API_KEY", value=gateway_key)
        print("Added CMU_AI_GATEWAY_API_KEY Space secret.")

    local_root = Path("local")
    readme_tmp = local_root / "data" / "SPACE_README.md"
    readme_tmp.write_text(SPACE_README, encoding="utf-8")

    ops = [
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(readme_tmp)),
        CommitOperationAdd(path_in_repo="Dockerfile", path_or_fileobj=str(local_root / "Dockerfile")),
        CommitOperationAdd(path_in_repo="app.py", path_or_fileobj=str(local_root / "app.py")),
        CommitOperationAdd(path_in_repo="requirements.txt", path_or_fileobj=str(local_root / "requirements.txt")),
        CommitOperationAdd(path_in_repo="config.json", path_or_fileobj=str(local_root / "config.json")),
        CommitOperationAdd(path_in_repo="data/corpus.csv", path_or_fileobj=str(local_root / "data" / "corpus.csv")),
    ]
    for fname in RUNTIME_SRC_FILES:
        ops.append(
            CommitOperationAdd(
                path_in_repo=f"src/{fname}",
                path_or_fileobj=str(local_root / "src" / fname),
            )
        )

    api.create_commit(
        repo_id=repo_id,
        repo_type="space",
        operations=ops,
        commit_message="Deploy Hector Boece QA FastAPI + RAG Space",
    )
    space_url = f"https://huggingface.co/spaces/{repo_id}"
    endpoint_url = f"https://{user.lower()}-{SPACE_NAME}.hf.space"
    print(f"Space page:    {space_url}")
    print(f"Endpoint URL:  {endpoint_url}")


if __name__ == "__main__":
    main()
