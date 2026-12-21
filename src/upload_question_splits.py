"""Upload the fixed dev/test question files to the existing corpus dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, get_token

from llm_client import _load_env_fallback


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--create-pr", action="store_true", help="Submit a pull request when direct dataset write access is unavailable.")
    args = parser.parse_args()
    manifest = json.loads((args.data_dir / "questions_split_manifest.json").read_text())
    operations = []
    for split in ("dev", "test"):
        path = args.data_dir / f"questions_{split}.jsonl"
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["splits"][split]["sha256"]:
            raise ValueError(f"Split has changed since it was fixed: {path}")
        operations.append(CommitOperationAdd(path_in_repo=path.name, path_or_fileobj=str(path)))
    token = _load_env_fallback("HF_TOKEN") or get_token()
    if not token:
        raise RuntimeError("Configure HF_TOKEN with write access to the existing dataset first.")
    api = HfApi(token=token)
    username = api.whoami()["name"]
    dataset_id = json.loads(args.config.read_text())["corpus_dataset"]
    info = api.repo_info(repo_id=dataset_id, repo_type="dataset")
    print(f"Uploading dev/test question files as {username} to {dataset_id}.", flush=True)
    commit = api.create_commit(
        repo_id=dataset_id,
        repo_type="dataset",
        operations=operations,
        parent_commit=info.sha,
        create_pr=args.create_pr,
        commit_message="Add fixed stratified HW4 dev/test questions from Pk_corpus.csv",
    )
    print(commit.pr_url or commit.commit_url)


if __name__ == "__main__":
    main()
