"""Uploads Shruti intent datasets to Hugging Face Hub (Umranz/shruti-intent-dataset)."""

from pathlib import Path

from huggingface_hub import HfApi

REPO_ID = "Umranz/shruti-intent-dataset"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

README_CONTENT = """---
language:
- en
- hi
license: mit
tags:
- text-classification
- intent-classification
- hinglish
- ai-companion
- shruti
size_categories:
- 1K<n<10K
---

# Shruti Intent Classification Dataset

High-diversity balanced intent classification dataset for **Shruti**, an AI companion application.

### Classes:
- `IMAGE_GENERATION`: User requests Shruti to take, generate, or send a photo/selfie of herself (in attire, scenes, companion requests, sweet phrasing, Hinglish dialects, typos).
- `TEXT_CHAT`: Conversational text, romance/compliments without photo requests, general photography technical Q&A, user sharing their own photos, and explicit negations/prohibitions ("photo mat bhejna", "don't send any photo").

### Files:
- `train.jsonl`: 3,600 balanced training samples.
- `test.jsonl`: 900 balanced evaluation samples.
- `intent_seed_100.jsonl`: 100 golden benchmark samples (50 IMAGE_GENERATION / 50 TEXT_CHAT).
"""


def main():
    api = HfApi()
    print(f"Uploading files to dataset repo {REPO_ID}...")

    # Upload README.md
    api.upload_file(
        path_or_fileobj=README_CONTENT.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=REPO_ID,
        repo_type="dataset",
    )
    print("Uploaded README.md")

    # Upload jsonl files
    for filename in ["train.jsonl", "test.jsonl", "intent_seed_100.jsonl"]:
        file_path = DATA_DIR / filename
        if file_path.exists():
            api.upload_file(
                path_or_fileobj=str(file_path),
                path_in_repo=filename,
                repo_id=REPO_ID,
                repo_type="dataset",
            )
            print(f"Uploaded {filename}")

    print("Dataset upload to Hugging Face completed successfully!")


if __name__ == "__main__":
    main()
