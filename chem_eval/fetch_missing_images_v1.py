"""
CHEM - fetch_missing_images_v1.py

Downloads ONLY the dev_unseen / test_unseen images that are missing from the repo copy,
from the same Hugging Face dataset the repo copy came from (neuralcatcher/hateful_memes,
pinned to the revision recorded in data/hateful_memes/hateful_memes/.cache).

Writes only into a NEW folder: E:/policy-guard-data/hateful_memes_missing_imgs_v1/img/
Existing files there are skipped (never overwritten). Nothing else is modified.

    .venv\\Scripts\\python.exe -m chem_eval.fetch_missing_images_v1 [--limit N]
"""

from __future__ import annotations

import argparse
import json
import os
import time

from huggingface_hub import hf_hub_download

REPO_ROOT = r"C:\Users\HP\OneDrive\Desktop\policy-guard-ai\data\hateful_memes\hateful_memes"
OUT_DIR = r"E:\policy-guard-data\hateful_memes_missing_imgs_v1"
HF_REPO = "neuralcatcher/hateful_memes"
REVISION = "d201c488dc7024623d1ecbcc987b3f132c4c2e12"


def missing_images():
    out = []
    for split in ("dev_unseen", "test_unseen"):
        with open(os.path.join(REPO_ROOT, f"{split}.jsonl"), encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if not os.path.isfile(os.path.join(REPO_ROOT, r["img"])):
                    out.append(r["img"].replace("\\", "/"))
    return sorted(set(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    todo = missing_images()
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(todo)} missing images to fetch from {HF_REPO}@{REVISION[:8]}")
    ok, fail = 0, []
    for i, rel in enumerate(todo, 1):
        if os.path.isfile(os.path.join(OUT_DIR, rel)):
            ok += 1
            continue
        for attempt in range(5):
            try:
                hf_hub_download(HF_REPO, rel, repo_type="dataset", revision=REVISION, local_dir=OUT_DIR)
                ok += 1
                break
            except Exception as exc:
                msg = str(exc)
                if "429" in msg and attempt < 4:
                    time.sleep(30 * (attempt + 1))
                    continue
                fail.append((rel, msg[:120]))
                break
        time.sleep(0.5)
        if i % 50 == 0:
            print(f"  {i}/{len(todo)} ok={ok} failed={len(fail)}")
    print(f"Done: ok={ok} failed={len(fail)}")
    for rel, msg in fail[:10]:
        print("  FAILED", rel, msg)


if __name__ == "__main__":
    main()
