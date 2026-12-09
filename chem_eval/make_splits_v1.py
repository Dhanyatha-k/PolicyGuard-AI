"""
CHEM - make_splits_v1.py

Builds the fixed evaluation protocol v1 for Hateful Memes.

Reads (never modifies):
    repo copy  : data/hateful_memes/hateful_memes/*.jsonl   (phase-2 labels)
    Kaggle copy: E:/policy-guard-data/hateful_memes_kaggle/data/*.jsonl (phase-1 labels)
    V4 caches  : E:/policy-guard-data/chem_graph_cache_v4/*.pt (only to verify row order)

Writes ONLY into a NEW folder (refuses to run if it already exists):
    E:/policy-guard-data/chem_splits_v1/
        train.jsonl         R_train, phase-2 labels             -> fitting only
        val.jsonl           dev_seen + 140 dev_unseen-only ids  -> checkpoint / threshold / hyper-params
        test_unseen.jsonl   primary final test                  -> evaluated ONCE at the end
        test_seen.jsonl     secondary final test                -> evaluated ONCE at the end
        v4_train_index_map.csv / v4_dev_index_map.csv  (V4 cache row -> id, phase-1 and phase-2 label)
        manifest.json       counts, labels, image coverage, overlap checks, source hashes

Run from the project root:
    .venv\\Scripts\\python.exe -m chem_eval.make_splits_v1
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter
from itertools import combinations

import torch

REPO_ROOT = r"C:\Users\HP\OneDrive\Desktop\policy-guard-ai\data\hateful_memes\hateful_memes"
KAGGLE_ROOT = r"E:\policy-guard-data\hateful_memes_kaggle\data"
V4_DIR = r"E:\policy-guard-data\chem_graph_cache_v4"
OUT_DIR = r"E:\policy-guard-data\chem_splits_v1"


def norm_id(value) -> str:
    s = str(value).strip()
    return str(int(s)) if s.isdigit() else s


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(root, fname):
    rows = []
    with open(os.path.join(root, fname), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def to_record(row, root, source):
    img_abs = os.path.abspath(os.path.join(root, row["img"]))
    return {
        "id": norm_id(row["id"]),
        "img": img_abs,
        "has_image": os.path.isfile(img_abs),
        "text": row.get("text", ""),
        "label": int(row["label"]),
        "source": source,
    }


def summarize(records):
    labels = Counter(r["label"] for r in records)
    with_img = [r for r in records if r["has_image"]]
    missing = [r for r in records if not r["has_image"]]
    return {
        "rows": len(records),
        "labels": {str(k): v for k, v in sorted(labels.items())},
        "with_image": len(with_img),
        "with_image_labels": {str(k): v for k, v in sorted(Counter(r["label"] for r in with_img).items())},
        "missing_image": len(missing),
        "missing_image_labels": {str(k): v for k, v in sorted(Counter(r["label"] for r in missing).items())},
    }


def main():
    if os.path.exists(OUT_DIR):
        raise SystemExit(f"{OUT_DIR} already exists. Refusing to overwrite. Use a new folder name.")

    # ---------------- repo (phase-2) splits ----------------
    r_train = [to_record(r, REPO_ROOT, "train") for r in load_jsonl(REPO_ROOT, "train.jsonl")]
    r_dev_seen = [to_record(r, REPO_ROOT, "dev_seen") for r in load_jsonl(REPO_ROOT, "dev_seen.jsonl")]
    r_dev_unseen = [to_record(r, REPO_ROOT, "dev_unseen") for r in load_jsonl(REPO_ROOT, "dev_unseen.jsonl")]
    r_test_seen = [to_record(r, REPO_ROOT, "test_seen") for r in load_jsonl(REPO_ROOT, "test_seen.jsonl")]
    r_test_unseen = [to_record(r, REPO_ROOT, "test_unseen") for r in load_jsonl(REPO_ROOT, "test_unseen.jsonl")]

    seen_ids = {r["id"] for r in r_dev_seen}
    val = r_dev_seen + [r for r in r_dev_unseen if r["id"] not in seen_ids]

    splits = {
        "train": r_train,
        "val": val,
        "test_unseen": r_test_unseen,
        "test_seen": r_test_seen,
    }

    # ---------------- leakage checks (hard fail) ----------------
    overlap = {}
    for a, b in combinations(splits, 2):
        shared = {r["id"] for r in splits[a]} & {r["id"] for r in splits[b]}
        overlap[f"{a}__{b}"] = len(shared)
        if shared:
            raise SystemExit(f"LEAKAGE: {len(shared)} ids shared between {a} and {b}. Aborting.")
    for name, recs in splits.items():
        ids = [r["id"] for r in recs]
        if len(ids) != len(set(ids)):
            raise SystemExit(f"Duplicate ids inside {name}. Aborting.")

    # Same image file used under two ids across splits?
    img_owner = {}
    img_cross = 0
    for name, recs in splits.items():
        for r in recs:
            key = os.path.basename(r["img"])
            if key in img_owner and img_owner[key] != name:
                img_cross += 1
            img_owner.setdefault(key, name)
    if img_cross:
        raise SystemExit(f"LEAKAGE: {img_cross} image files appear in more than one split.")

    # ---------------- V4 cache row maps (phase-1 -> phase-2 labels) ----------------
    p2 = {r["id"]: r["label"] for r in r_train + r_dev_seen}
    maps = {}
    for split_name, fname in (("train", "train.jsonl"), ("dev", "dev.jsonl")):
        k_rows = load_jsonl(KAGGLE_ROOT, fname)
        cache = torch.load(os.path.join(V4_DIR, f"{split_name}_text_image_v4.pt"),
                           map_location="cpu", weights_only=False)
        ys = [int(g.y.view(-1)[0]) for g in cache["graphs"]]
        if len(ys) != len(k_rows) or cache["skipped_keys"]:
            raise SystemExit(f"V4 {split_name} cache rows do not line up with Kaggle {fname}.")
        mismatch = sum(1 for y, r in zip(ys, k_rows) if y != int(r["label"]))
        if mismatch:
            raise SystemExit(f"V4 {split_name}: {mismatch} cache labels differ from Kaggle order. Aborting.")
        rows = []
        for i, r in enumerate(k_rows):
            rid = norm_id(r["id"])
            rows.append({"cache_index": i, "id": rid,
                         "phase1_label": int(r["label"]), "phase2_label": p2[rid]})
        maps[split_name] = rows

    # ---------------- write (new folder only) ----------------
    os.makedirs(OUT_DIR, exist_ok=False)
    for name, recs in splits.items():
        with open(os.path.join(OUT_DIR, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for split_name, rows in maps.items():
        with open(os.path.join(OUT_DIR, f"v4_{split_name}_index_map.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["cache_index", "id", "phase1_label", "phase2_label"])
            w.writeheader()
            w.writerows(rows)

    sources = {f: sha256_file(os.path.join(REPO_ROOT, f)) for f in (
        "train.jsonl", "dev_seen.jsonl", "dev_unseen.jsonl", "test_seen.jsonl", "test_unseen.jsonl")}
    manifest = {
        "protocol": "chem_splits_v1",
        "labels": "phase-2 (repo copy)",
        "roles": {
            "train": "fit models and scalers only",
            "val": "checkpoint, threshold and hyper-parameter selection",
            "test_unseen": "primary final test, evaluate once per final model",
            "test_seen": "secondary final test, evaluate once per final model",
        },
        "splits": {name: summarize(recs) for name, recs in splits.items()},
        "pairwise_id_overlap": overlap,
        "v4_relabel": {
            name: sum(1 for r in rows if r["phase1_label"] != r["phase2_label"]) for name, rows in maps.items()
        },
        "source_sha256": sources,
    }
    with open(os.path.join(OUT_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(json.dumps(manifest, indent=2))
    print(f"\nWrote protocol v1 to {OUT_DIR}")


if __name__ == "__main__":
    main()
