"""
CHEM - VLM step 1 (LOCAL): build the small private Kaggle upload for Qwen2-VL-2B LoRA.

What it READS (never writes):
  * E:\\policy-guard-data\\chem_splits_v1\\train.jsonl and val.jsonl   (phase-2 labels, protocol v1)
  * the local meme images listed in those two files
  * E:\\policy-guard-data\\hateful_memes_kaggle\\data\\img  (only to list file names and hash a sample)
It NEVER opens test_seen.jsonl or test_unseen.jsonl.

What it WRITES (a brand-new folder; it refuses to run if the folder already exists):
  E:\\policy-guard-data\\vlm_kaggle_upload_v1\\
     train.jsonl               8,500 rows: id, img_file, text, label, source
     val.jsonl                 614 rows (val memes WITH an image): id, img_file, text, label, source
     extra_val_img\\*.png       copies of the 114 val images (all dev_unseen, all label 0) that are NOT in the
                               public Kaggle image copy, so the validation population is identical to ALIGN's
     image_sha256_check.json   SHA-256 of 60 sampled images (50 train, 10 val) that the notebook re-checks against
                               the attached public Kaggle image copy before training
     manifest.json             counts, label balance, excluded ids, SHA-256 of every file written

Usage:  .venv\\Scripts\\python.exe chem_vlm\\prep_kaggle_upload.py            (dry run: prints the plan, writes nothing)
        .venv\\Scripts\\python.exe chem_vlm\\prep_kaggle_upload.py --write    (creates the folder)
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import sys
from collections import Counter

SPLITS = r"E:\policy-guard-data\chem_splits_v1"
KAGGLE_IMG = r"E:\policy-guard-data\hateful_memes_kaggle\data\img"
OUT = r"E:\policy-guard-data\vlm_kaggle_upload_v1"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_split(name):
    assert name in ("train", "val"), "this script must never read a test split"
    with open(os.path.join(SPLITS, f"{name}.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="actually create the upload folder")
    args = ap.parse_args()

    kaggle_files = set(os.listdir(KAGGLE_IMG))
    train, val = read_split("train"), read_split("val")

    # ---- rows ------------------------------------------------------------------------------------
    def row(r):
        return {"id": str(r["id"]), "img_file": os.path.basename(r["img"]), "text": r["text"],
                "label": int(r["label"]), "source": r["source"]}

    train_rows = [row(r) for r in train]
    assert all(r["has_image"] for r in train), "every train meme should have an image"
    val_excluded = [str(r["id"]) for r in val if not r["has_image"]]
    val_rows = [row(r) for r in val if r["has_image"]]
    assert len(train_rows) == 8500 and len(val_rows) == 614 and len(val_excluded) == 26
    assert not ({r["id"] for r in train_rows} & {r["id"] for r in val_rows}), "train/val id overlap"
    assert sum(r["source"] == "dev_seen" for r in val_rows) == 500

    # ---- images: which are in the public Kaggle copy, which must be uploaded ------------------------
    src_path = {str(r["id"]): r["img"] for r in train + val if r["has_image"]}
    missing_train = [r for r in train_rows if r["img_file"] not in kaggle_files]
    extra_val = [r for r in val_rows if r["img_file"] not in kaggle_files]
    assert not missing_train, f"{len(missing_train)} train images not in the Kaggle copy"
    extra_mb = sum(os.path.getsize(src_path[r["id"]]) for r in extra_val) / 2**20

    # ---- hash sample: proves the attached public copy holds the same image bytes -----------------------
    rng = random.Random(0)
    in_k_val = [r for r in val_rows if r["img_file"] in kaggle_files]
    sample = rng.sample(train_rows, 50) + rng.sample(in_k_val, 10)
    checks = {}
    for r in sample:
        h_local = sha256(src_path[r["id"]])
        h_kag = sha256(os.path.join(KAGGLE_IMG, r["img_file"]))
        assert h_local == h_kag, f"local image differs from the Kaggle copy for {r['img_file']}"
        checks[r["img_file"]] = h_local

    print(f"train rows {len(train_rows)} labels {dict(Counter(r['label'] for r in train_rows))}")
    print(f"val rows {len(val_rows)} (dev_seen {sum(r['source']=='dev_seen' for r in val_rows)}), "
          f"excluded (no image) {len(val_excluded)}")
    print(f"val images NOT in public Kaggle copy: {len(extra_val)} "
          f"(sources {dict(Counter(r['source'] for r in extra_val))}, labels {dict(Counter(r['label'] for r in extra_val))}, "
          f"{extra_mb:.1f} MB) -> copied to extra_val_img/")
    print(f"hash sample: {len(checks)}/60 local images byte-identical to the Kaggle copy")

    if not args.write:
        print("\nDRY RUN: nothing written. Re-run with --write to create", OUT)
        return
    if os.path.exists(OUT):
        sys.exit(f"{OUT} already exists; refusing to overwrite.")

    os.makedirs(os.path.join(OUT, "extra_val_img"))
    for name, rows in (("train.jsonl", train_rows), ("val.jsonl", val_rows)):
        with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for r in extra_val:
        shutil.copy2(src_path[r["id"]], os.path.join(OUT, "extra_val_img", r["img_file"]))  # copy, source untouched
    with open(os.path.join(OUT, "image_sha256_check.json"), "w", encoding="utf-8") as f:
        json.dump(checks, f, indent=1)

    written = {}
    for root, _, files in os.walk(OUT):
        for fn in files:
            p = os.path.join(root, fn)
            written[os.path.relpath(p, OUT).replace("\\", "/")] = sha256(p)
    manifest = {
        "purpose": "CHEM VLM (Qwen2-VL-2B LoRA) private Kaggle upload; train + val only, no test data",
        "source_splits": SPLITS, "labels": "phase-2 (repo copy), unchanged",
        "train": {"rows": len(train_rows), "labels": dict(Counter(r["label"] for r in train_rows))},
        "val": {"rows": len(val_rows), "dev_seen": 500, "dev_unseen_only": len(val_rows) - 500,
                "labels": dict(Counter(r["label"] for r in val_rows)),
                "excluded_no_image_ids": val_excluded},
        "extra_val_img": {"count": len(extra_val), "MB": round(extra_mb, 1),
                          "reason": "dev_unseen-only val memes are not in the public Kaggle image copy"},
        "files_sha256": written,
    }
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    total = sum(os.path.getsize(os.path.join(r, fn)) for r, _, fs in os.walk(OUT) for fn in fs) / 2**20
    print(f"\nWROTE {OUT}  ({len(written) + 1} files, {total:.1f} MB)")


if __name__ == "__main__":
    main()
