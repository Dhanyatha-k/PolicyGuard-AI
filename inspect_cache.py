import glob
import json
import os
from collections import Counter

import torch

CACHE = r"E:\policy-guard-data\chem_graph_cache_v4\train_text_image_v4.pt"

print("=== PART 1: graph cache ===")
obj = torch.load(CACHE, map_location="cpu", weights_only=False)
print("Top-level type:", type(obj).__name__)

if isinstance(obj, dict):
    print("Keys:", list(obj.keys()))
    graphs = obj.get("graphs", [])
else:
    graphs = obj

print("Number of graphs:", len(graphs))

g = graphs[0]
print("First graph type:", type(g).__name__)
print("First graph:", g)

k = g.keys
k = k() if callable(k) else k
print("Fields on a graph:", list(k))

node_counts = Counter()
edge_counts = Counter()
labels = Counter()

for g in graphs:
    try:
        node_counts[int(g.x.size(0))] += 1
        edge_counts[int(g.edge_index.size(1))] += 1
        labels[int(g.y.view(-1)[0])] += 1
    except Exception as e:
        print("Problem reading a graph:", e)
        break

print("Nodes per graph (count: how many graphs):", dict(sorted(node_counts.items())))
print("Edges per graph (count: how many graphs):", dict(sorted(edge_counts.items())[:15]))
print("Labels (0 safe, 1 harmful):", dict(labels))

print()
print("=== PART 2: label files ===")
roots = [
    r"E:\policy-guard-data\hateful_memes_kaggle\data",
    r"C:\Users\HP\OneDrive\Desktop\policy-guard-ai\data\hateful_memes",
]
for root in roots:
    for path in glob.glob(os.path.join(root, "**", "*.jsonl"), recursive=True):
        counts = Counter()
        total = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                counts[row.get("label", "no label field")] += 1
                total += 1
        print(path)
        print("   rows:", total, "| labels:", dict(counts))