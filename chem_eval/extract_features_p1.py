"""
CHEM - extract_features_p1.py  (feature extraction only, no training)

For every protocol-v1 split (train, val, test_unseen, test_seen) computes:
    clip_text   : CLIP ViT-B/32 text embedding (512, L2-normalised, truncate=True)
    clip_image  : CLIP ViT-B/32 image embedding (512, L2-normalised), zeros if no image
    roberta_text: roberta-base mean-pooled embedding (768), same recipe as encoders/text_encoder.py

Writes ONLY to a new folder: E:/policy-guard-data/clip_b32_features_v1/<split>.pt
Refuses to overwrite an existing split file.

    .venv\\Scripts\\python.exe -m chem_eval.extract_features_p1
"""

from __future__ import annotations

import os
import time

import clip
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer

from chem_eval.protocol import load_split

OUT_DIR = r"E:\policy-guard-data\clip_b32_features_v1"
BATCH = 32


@torch.no_grad()
def main():
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    os.makedirs(OUT_DIR, exist_ok=True)
    model, preprocess = clip.load("ViT-B/32", device="cpu")
    model.eval()
    tok = AutoTokenizer.from_pretrained("roberta-base")
    rob = AutoModel.from_pretrained("roberta-base").eval()

    for split in ("train", "val", "test_unseen", "test_seen"):
        out_path = os.path.join(OUT_DIR, f"{split}.pt")
        if os.path.exists(out_path):
            print(f"{out_path} exists, skipping (never overwritten).")
            continue
        recs = load_split(split)
        t0 = time.time()
        ct, ci, rt = [], [], []
        for s in range(0, len(recs), BATCH):
            batch = recs[s:s + BATCH]
            texts = [r["text"] or "" for r in batch]

            tt = clip.tokenize(texts, truncate=True)
            f = model.encode_text(tt).float()
            ct.append(f / f.norm(dim=-1, keepdim=True))

            imgs, mask = [], []
            for r in batch:
                if r["has_image"]:
                    with Image.open(r["img"]) as im:
                        imgs.append(preprocess(im.convert("RGB")))
                    mask.append(True)
                else:
                    mask.append(False)
            emb = torch.zeros(len(batch), 512)
            if imgs:
                f = model.encode_image(torch.stack(imgs)).float()
                f = f / f.norm(dim=-1, keepdim=True)
                emb[torch.tensor(mask)] = f
            ci.append(emb)

            enc = tok(texts, return_tensors="pt", truncation=True, max_length=256, padding=True)
            hid = rob(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).type_as(hid)
            rt.append((hid * m).sum(1) / m.sum(1).clamp(min=1e-9))

            if (s // BATCH) % 40 == 0:
                print(f"  {split}: {s + len(batch)}/{len(recs)}  {time.time() - t0:.0f}s", flush=True)

        torch.save({
            "ids": [r["id"] for r in recs],
            "labels": torch.tensor([r["label"] for r in recs]),
            "has_image": torch.tensor([r["has_image"] for r in recs]),
            "clip_text": torch.cat(ct),
            "clip_image": torch.cat(ci),
            "roberta_text": torch.cat(rt),
            "meta": {"clip": "openai ViT-B/32", "roberta": "roberta-base mean-pool max_len 256",
                     "protocol": "chem_splits_v1"},
        }, out_path)
        print(f"Saved {out_path} ({len(recs)} rows, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
