"""Upload corpus.csv and a minimal dataset card publicly to Hugging Face."""

from __future__ import annotations

from pathlib import Path
from huggingface_hub import HfApi

REPO_NAME = "hector-boece-corpus"

MINIMAL_README = """---
configs:
- config_name: default
  data_files:
  - split: train
    path: corpus.csv
---

# Hector Boece Corpus

Assigned person: Hector Boece
Team: Karthik Prakash, Prajwal Kadri

350 plain-text documents (`title`, `pageid`, `text`) collected for 11-697 HW4 from public sources whose `robots.txt` allows access: English Wikipedia (247 articles via the MediaWiki API), English Wikisource (82 historical dictionary and encyclopedia entries via `action=parse`), and public-domain volumes on the Internet Archive (21 chapters covering the University of Aberdeen, Bishop Elphinstone, and Boece's works). Texts were normalized to plain text, filtered for stubs and off-topic namesakes, and deduplicated by `pageid`, title, and content hash.
"""


def load_hf_token(env_path: Path = Path(".env")) -> str:
    if not env_path.exists():
        raise FileNotFoundError(f"Missing {env_path}")
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith("HF_TOKEN="):
            token = line.split("=", 1)[1].strip().strip('"').strip("'")
            if token:
                return token
    raise RuntimeError("HF_TOKEN not found in .env")


def main() -> None:
    token = load_hf_token()
    api = HfApi(token=token)
    user = api.whoami()["name"]
    repo_id = f"{user}/{REPO_NAME}"

    api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        private=False,
        exist_ok=True,
    )
    print(f"Dataset repo ready: https://huggingface.co/datasets/{repo_id}")

    readme_path = Path("local/data/HF_README.md")
    readme_path.write_text(MINIMAL_README, encoding="utf-8")

    api.upload_file(
        path_or_fileobj=str(readme_path),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Add minimal dataset card",
    )
    api.upload_file(
        path_or_fileobj="local/data/corpus.csv",
        path_in_repo="corpus.csv",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Upload Hector Boece corpus.csv (350 docs)",
    )
    print("Upload complete.")


if __name__ == "__main__":
    main()
