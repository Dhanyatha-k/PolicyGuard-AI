"""
CHEM - extract_features_clipL14.py  (P2 feature extraction only, no training)

CLIP ViT-L/14 (openai) text + image embeddings (768-d, L2-normalised) for every
protocol-v1 split. Writes ONLY to a new folder: E:/policy-guard-data/clip_l14_features_v1/
and never overwrites an existing split file.

Timing only (writes nothing):
    .venv\\Scripts\\python.exe -m chem_eval.extract_features_clipL14 --time 50
Full run:
    .venv\\Scripts\\python.exe -m chem_eval.extract_features_clipL14
"""

from __future__ import annotations

import argparse
import os
import time

import clip
import torch
from PIL import Image

from chem_eval.protocol import load_split

OUT_DIR = r"E:\policy-guard-data\clip_l14_features_v1"
BATCH = 16
SPLITS = ("train", "val", "test_unseen", "test_seen")


@torch.no_grad()
def encode(model, preprocess, recs):
    texts = [r["text"] or "" for r in recs]
    t = model.encode_text(clip.tokenize(texts, truncate=True)).float()
    t = t / t.norm(dim=-1, keepdim=True)
    emb = torch.zeros(len(recs), t.shape[1])
    mask = [r["has_image"] for r in recs]
    imgs = []
    for r in recs:
        if r["has_image"]:
            with Image.open(r["img"]) as im:
                imgs.append(preprocess(im.convert("RGB")))
    if imgs:
        f = model.encode_image(torch.stack(imgs)).float()
        emb[torch.tensor(mask)] = f / f.norm(dim=-1, keepdim=True)
    return t, emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", type=int, default=0, help="time N train memes and exit (writes nothing)")
    args = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    t0 = time.time()
    model, preprocess = clip.load("ViT-L/14", device="cpu")
    model.eval()
    print(f"Model loaded in {time.time() - t0:.0f}s", flush=True)

    if args.time:
        recs = load_split("train")[: args.time]
        encode(model, preprocess, recs[:2])  # warm-up
        t0 = time.time()
        for s in range(0, len(recs), BATCH):
            encode(model, preprocess, recs[s:s + BATCH])
        per = (time.time() - t0) / len(recs)
        total = sum(len(load_split(s)) for s in SPLITS)
        print(f"{per:.2f} s per meme over {len(recs)} memes -> estimated {per * total / 3600:.1f} h "
              f"for all {total} memes", flush=True)
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    for split in SPLITS:
        out_path = os.path.join(OUT_DIR, f"{split}.pt")
        if os.path.exists(out_path):
            print(f"{out_path} exists, skipping (never overwritten).")
            continue
        recs = load_split(split)
        t0 = time.time()
        ts, is_ = [], []
        for s in range(0, len(recs), BATCH):
            t, i = encode(model, preprocess, recs[s:s + BATCH])
            ts.append(t); is_.append(i)
            if (s // BATCH) % 40 == 0:
                print(f"  {split}: {s + len(recs[s:s + BATCH])}/{len(recs)}  {time.time() - t0:.0f}s", flush=True)
        torch.save({
            "ids": [r["id"] for r in recs],
            "labels": torch.tensor([r["label"] for r in recs]),
            "has_image": torch.tensor([r["has_image"] for r in recs]),
            "clip_text": torch.cat(ts),
            "clip_image": torch.cat(is_),
            "meta": {"clip": "openai ViT-L/14", "protocol": "chem_splits_v1"},
        }, out_path)
        print(f"Saved {out_path} ({len(recs)} rows, {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
