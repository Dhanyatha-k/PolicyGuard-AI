"""
CHEM - inspect_cache2.py  (READ-ONLY diagnostic)

What it checks:
  1. What node_meta contains for graphs with 2, 3 and 4 nodes (V4 train cache),
     and whether the extra nodes carry new features or copies of the base nodes.
  2. Whether every edge has its reverse edge (i->j and j->i).
  3. Which ids are shared between the Kaggle copy on E: (train, dev, test) and the
     repo copy (train, dev_seen, dev_unseen, test_seen, test_unseen).
  4. Whether labels (and texts) disagree for shared ids.
  5. How many referenced images exist per split.
  6. Whether the V4 cache keys match the Kaggle files (cache provenance).

This script only READS files. It does not write, move or delete anything.
Run from the project root:
    python inspect_cache2.py
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from itertools import combinations

import torch

V4_DIR = r"E:\policy-guard-data\chem_graph_cache_v4"
KAGGLE_ROOT = r"E:\policy-guard-data\hateful_memes_kaggle\data"
REPO_ROOT = r"C:\Users\HP\OneDrive\Desktop\policy-guard-ai\data\hateful_memes\hateful_memes"

SPLITS = {
    "K_train": (KAGGLE_ROOT, "train.jsonl"),
    "K_dev": (KAGGLE_ROOT, "dev.jsonl"),
    "K_test": (KAGGLE_ROOT, "test.jsonl"),
    "R_train": (REPO_ROOT, "train.jsonl"),
    "R_dev_seen": (REPO_ROOT, "dev_seen.jsonl"),
    "R_dev_unseen": (REPO_ROOT, "dev_unseen.jsonl"),
    "R_test_seen": (REPO_ROOT, "test_seen.jsonl"),
    "R_test_unseen": (REPO_ROOT, "test_unseen.jsonl"),
}


def norm_id(value) -> str:
    """Kaggle stores ids as ints (1235), repo as strings ('01235')."""
    s = str(value).strip()
    return str(int(s)) if s.isdigit() else s


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def section(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ----------------------------------------------------------------------
# PART 1 + 2: graph cache
# ----------------------------------------------------------------------
def inspect_cache(name):
    path = os.path.join(V4_DIR, f"{name}_text_image_v4.pt")
    section(f"PART 1/2: {path}")
    obj = torch.load(path, map_location="cpu", weights_only=False)
    graphs = obj["graphs"]
    print("graphs:", len(graphs), "| processed_keys:", len(obj["processed_keys"]),
          "| skipped_keys:", len(obj["skipped_keys"]))

    shown = set()
    pattern_counts = Counter()
    dup_feature_graphs = 0
    graphs_all_reversed = 0
    edges_total = 0
    edges_with_reverse = 0
    edge_type_counts = Counter()
    text_has_incoming = 0

    for g in graphs:
        n = int(g.x.size(0))
        meta = list(g.node_meta)
        pattern = tuple(f"{m.get('id')}:{m.get('label')}" for m in meta)
        pattern_counts[(n, pattern)] += 1

        if n in (2, 3, 4) and n not in shown:
            shown.add(n)
            print(f"\n--- Example graph with {n} nodes (label y={int(g.y.view(-1)[0])}) ---")
            for m in meta:
                print("   ", {k: m.get(k) for k in (
                    "index", "id", "label", "type", "modality", "confidence",
                    "harmful_signal", "policy_category")})
            print("    edge_index:", g.edge_index.tolist())
            print("    edge_type :", g.edge_type.tolist())

        # Are extra nodes just copies of text_0 / image_0 features?
        base_rows = {}
        for m in meta:
            if m.get("id") in ("text_0", "image_0"):
                base_rows[m.get("type")] = g.x[int(m["index"])]
        copies = 0
        for m in meta:
            if m.get("id") in ("text_0", "image_0"):
                continue
            base = base_rows.get(m.get("type"))
            if base is not None and torch.equal(g.x[int(m["index"])], base):
                copies += 1
        if n > 2 and copies == n - 2:
            dup_feature_graphs += 1

        ei = g.edge_index.t().tolist()
        pairs = set(map(tuple, ei))
        rev = sum(1 for (a, b) in pairs if (b, a) in pairs)
        edges_total += len(pairs)
        edges_with_reverse += rev
        if rev == len(pairs):
            graphs_all_reversed += 1
        edge_type_counts.update(g.edge_type.tolist())
        text_idx = [int(m["index"]) for m in meta if m.get("id") == "text_0"]
        if text_idx and any(b == text_idx[0] for (_, b) in pairs):
            text_has_incoming += 1

    print("\nMost common node patterns (nodes, [id:label ...]) -> count:")
    for (n, pattern), c in pattern_counts.most_common(12):
        print(f"   {n} nodes {list(pattern)} -> {c}")
    print("\nGraphs with >2 nodes whose extra nodes are EXACT copies of base features:",
          dup_feature_graphs, "of", sum(1 for g in graphs if g.x.size(0) > 2))
    print("Edge types (id -> count):", dict(sorted(edge_type_counts.items())))
    print(f"Edges with a reverse edge: {edges_with_reverse} / {edges_total}")
    print(f"Graphs where EVERY edge has its reverse: {graphs_all_reversed} / {len(graphs)}")
    print(f"Graphs where text_0 receives any incoming edge: {text_has_incoming} / {len(graphs)}")
    return obj


# ----------------------------------------------------------------------
# PART 6: cache provenance (recompute the keys model/train.py uses)
# ----------------------------------------------------------------------
def sample_key(index, sample):
    payload = {"index": index, "id": sample["id"], "img": sample["img"],
               "text": sample["text"], "label": sample["label"]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False)
                          .encode("utf-8")).hexdigest()


def provenance(cache_obj, root, fname, tag):
    rows = load_jsonl(os.path.join(root, fname))
    abs_root = os.path.abspath(root)
    keys = set()
    for i, r in enumerate(rows):
        rel = r.get("img", "")
        s = {"id": str(r.get("id", i + 1)),
             "img": os.path.abspath(os.path.join(abs_root, rel)) if rel else "",
             "text": r.get("text", ""),
             "label": int(r["label"]) if "label" in r else -1}
        keys.add(sample_key(i, s))
    covered = set(cache_obj["processed_keys"]) | set(cache_obj["skipped_keys"])
    print(f"   {tag}: {len(keys & covered)} of {len(covered)} cache keys match {fname} in {root}")


# ----------------------------------------------------------------------
# PART 3/4/5: dataset copies
# ----------------------------------------------------------------------
def inspect_datasets():
    section("PART 3/4/5: dataset copies")
    data = {}
    for name, (root, fname) in SPLITS.items():
        path = os.path.join(root, fname)
        if not os.path.isfile(path):
            print(f"{name}: MISSING {path}")
            continue
        rows = load_jsonl(path)
        by_id = {}
        dup = 0
        for r in rows:
            k = norm_id(r.get("id"))
            if k in by_id:
                dup += 1
            by_id[k] = r
        labels = Counter(r.get("label", "none") for r in rows)
        present = sum(1 for r in rows
                      if os.path.isfile(os.path.join(root, r.get("img", ""))))
        data[name] = by_id
        print(f"{name:14s} rows={len(rows):5d} unique_ids={len(by_id):5d} dup_ids={dup:3d} "
              f"labels={dict(labels)} images_found={present}/{len(rows)}")

    for root in (KAGGLE_ROOT, REPO_ROOT):
        img_dir = os.path.join(root, "img")
        n = len([f for f in os.listdir(img_dir) if f.lower().endswith(".png")]) \
            if os.path.isdir(img_dir) else 0
        print(f"PNG files in {img_dir}: {n}")

    print("\nShared ids between splits (only non-zero pairs):")
    print(f"   {'split A':14s} {'split B':14s} {'shared':>6s} {'label_diff':>10s} {'text_diff':>9s}")
    for a, b in combinations(data, 2):
        shared = set(data[a]) & set(data[b])
        if not shared:
            continue
        lab = sum(1 for k in shared
                  if "label" in data[a][k] and "label" in data[b][k]
                  and int(data[a][k]["label"]) != int(data[b][k]["label"]))
        txt = sum(1 for k in shared
                  if (data[a][k].get("text") or "").strip() != (data[b][k].get("text") or "").strip())
        print(f"   {a:14s} {b:14s} {len(shared):6d} {lab:10d} {txt:9d}")

    # Same-split ids for direct identity checks.
    for a, b in (("K_train", "R_train"), ("K_dev", "R_dev_seen"), ("K_test", "R_test_seen")):
        if a in data and b in data:
            sa, sb = set(data[a]), set(data[b])
            print(f"\n{a} vs {b}: only in {a}={len(sa - sb)}, only in {b}={len(sb - sa)}, "
                  f"identical sets={sa == sb}")
    return data


def main():
    train_obj = inspect_cache("train")
    dev_obj = inspect_cache("dev")
    data = inspect_datasets()

    section("PART 6: which files built the V4 cache?")
    for root in (KAGGLE_ROOT,):
        provenance(train_obj, root, "train.jsonl", "V4 train vs Kaggle train")
        provenance(dev_obj, root, "dev.jsonl", "V4 dev   vs Kaggle dev")
    print("\nDone. Nothing was written.")


if __name__ == "__main__":
    main()
