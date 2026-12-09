"""
CHEM - extract_features_clipL14_resumable.py   (P2 feature extraction, resumable, no training)

CLIP ViT-L/14 (openai) text + image embeddings (768-d, L2-normalised) for every
protocol-v1 split: train, val, test_unseen, test_seen.

Output (NEW folder only; nothing existing is touched):
    E:/policy-guard-data/clip_l14_features_v1/
        _chunks/<split>/chunk_<start>.pt   one file per 1,000 memes (the saved progress)
        progress.json                      chunks done, memes done, timestamps
        missing_images.json                ids skipped for having no image file (per split)
        <split>.pt                         final file, assembled when all its chunks exist

Missing images: the meme keeps its CLIP *text* embedding; its image embedding is all
zeros and has_image=False, and its id is listed in missing_images.json.

Resume: just run the same command again. Every chunk file that already exists (and whose
ids match the split) is skipped, so at most the last unfinished 1,000-meme chunk is redone.
Chunks are written to a .tmp file first and then renamed, so a crash never leaves a
half-written chunk. No existing file is ever overwritten (final files are skipped if present).

    .venv\\Scripts\\python.exe -m chem_eval.extract_features_clipL14_resumable --plan   (prints the plan, writes nothing)
    .venv\\Scripts\\python.exe -m chem_eval.extract_features_clipL14_resumable          (run / resume)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time

import torch

from chem_eval.protocol import load_split

OUT_DIR = r"E:\policy-guard-data\clip_l14_features_v1"
CHUNK_DIR = os.path.join(OUT_DIR, "_chunks")
PROGRESS = os.path.join(OUT_DIR, "progress.json")
MISSING = os.path.join(OUT_DIR, "missing_images.json")
SPLITS = ("train", "val", "test_unseen", "test_seen")
CHUNK = 1000
BATCH = 16
SEC_PER_IMAGE = 1.72  # measured on this laptop, 50 memes, 2026-12-08


def _pkg_version(md):
    for name in ("clip", "openai-clip", "clip-anytorch"):
        try:
            return f"{name}=={md.version(name)}"
        except Exception:
            continue
    return "unknown"


def chunk_path(split, start):
    return os.path.join(CHUNK_DIR, split, f"chunk_{start:05d}.pt")


def chunk_ok(split, start, ids):
    p = chunk_path(split, start)
    if not os.path.exists(p):
        return False
    try:
        return torch.load(p, weights_only=False)["ids"] == ids
    except Exception:
        return False


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def plan():
    total_left = 0
    for split in SPLITS:
        recs = load_split(split)
        final = os.path.join(OUT_DIR, f"{split}.pt")
        n_img = sum(r["has_image"] for r in recs)
        starts = list(range(0, len(recs), CHUNK))
        done = [s for s in starts if chunk_ok(split, s, [r["id"] for r in recs[s:s + CHUNK]])]
        left_img = sum(r["has_image"] for s in starts if s not in done for r in recs[s:s + CHUNK])
        total_left += left_img
        print(f"{split:12s} memes={len(recs):5d} images={n_img:5d} missing={len(recs) - n_img:3d} "
              f"chunks={len(starts):2d} done={len(done):2d} final_exists={os.path.exists(final)}")
    print(f"Images still to encode: {total_left} -> about {total_left * SEC_PER_IMAGE / 3600:.1f} h")


@torch.no_grad()
def run():
    import clip
    from PIL import Image

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    model, preprocess = clip.load("ViT-L/14", device="cpu")
    model.eval()
    os.makedirs(OUT_DIR, exist_ok=True)

    progress = json.load(open(PROGRESS, encoding="utf-8")) if os.path.exists(PROGRESS) else {"runs": []}
    import hashlib
    import importlib.metadata as md
    wpath = os.path.join(os.path.expanduser("~"), ".cache", "clip", "ViT-L-14.pt")
    h = hashlib.sha256()
    with open(wpath, "rb") as wf:
        for blk in iter(lambda: wf.read(1 << 20), b""):
            h.update(blk)
    split_sha = {}
    for s in SPLITS:
        with open(os.path.join(r"E:\policy-guard-data\chem_splits_v1", f"{s}.jsonl"), "rb") as sf:
            split_sha[s] = hashlib.sha256(sf.read()).hexdigest()
    model_info = {"model": "openai CLIP ViT-L/14", "weights_file": wpath, "weights_sha256": h.hexdigest(),
                  "clip_package": _pkg_version(md), "torch": torch.__version__,
                  "embedding_dim": 768, "normalised": "L2",
                  "split_files_sha256": split_sha, "row_order": "fixed order of chem_splits_v1/<split>.jsonl",
                  "missing_image_rule": "has_image=False rows must be excluded from text+image training/eval"}
    if "model_info" in progress and progress["model_info"]["weights_sha256"] != model_info["weights_sha256"]:
        raise SystemExit("Model weights differ from the run that saved earlier chunks. Stopping.")
    if "model_info" in progress and progress["model_info"]["split_files_sha256"] != split_sha:
        raise SystemExit("Split files changed since earlier chunks were saved. Stopping.")
    progress["model_info"] = model_info
    progress["runs"].append({"started": dt.datetime.now().isoformat(timespec="seconds")})
    missing = {}

    for split in SPLITS:
        recs = load_split(split)
        missing[split] = [r["id"] for r in recs if not r["has_image"]]
        write_json(MISSING, missing)
        final = os.path.join(OUT_DIR, f"{split}.pt")
        if os.path.exists(final):
            print(f"{final} exists, skipping split (never overwritten).", flush=True)
            continue
        os.makedirs(os.path.join(CHUNK_DIR, split), exist_ok=True)
        starts = list(range(0, len(recs), CHUNK))

        for start in starts:
            part = recs[start:start + CHUNK]
            ids = [r["id"] for r in part]
            if chunk_ok(split, start, ids):
                print(f"  {split} chunk {start}: already saved, skipping", flush=True)
                continue
            t0 = time.time()
            ts, ims = [], []
            for s in range(0, len(part), BATCH):
                b = part[s:s + BATCH]
                t = model.encode_text(clip.tokenize([r["text"] or "" for r in b], truncate=True)).float()
                ts.append(t / t.norm(dim=-1, keepdim=True))
                emb = torch.zeros(len(b), 768)
                mask = [r["has_image"] for r in b]
                pix = []
                for r in b:
                    if r["has_image"]:
                        with Image.open(r["img"]) as im:
                            pix.append(preprocess(im.convert("RGB")))
                if pix:
                    f = model.encode_image(torch.stack(pix)).float()
                    emb[torch.tensor(mask)] = f / f.norm(dim=-1, keepdim=True)
                ims.append(emb)
            p = chunk_path(split, start)
            torch.save({"ids": ids, "labels": torch.tensor([r["label"] for r in part]),
                        "has_image": torch.tensor([r["has_image"] for r in part]),
                        "clip_text": torch.cat(ts), "clip_image": torch.cat(ims)}, p + ".tmp")
            os.replace(p + ".tmp", p)
            progress[f"{split}:{start}"] = {"n": len(part), "seconds": round(time.time() - t0),
                                            "saved": dt.datetime.now().isoformat(timespec="seconds")}
            write_json(PROGRESS, progress)
            print(f"  {split} chunk {start}-{start + len(part) - 1} saved in {time.time() - t0:.0f}s", flush=True)

        parts = [torch.load(chunk_path(split, s), weights_only=False) for s in starts]
        out = {k: torch.cat([c[k] for c in parts]) for k in ("labels", "has_image", "clip_text", "clip_image")}
        out["ids"] = [i for c in parts for i in c["ids"]]
        if out["ids"] != [r["id"] for r in recs]:
            raise SystemExit(f"{split}: assembled ids do not match the split. Not writing final file.")
        out["meta"] = {"clip": "openai ViT-L/14", "protocol": "chem_splits_v1",
                       "missing_images": len(missing[split]), "image_embedding_for_missing": "zeros"}
        torch.save(out, final + ".tmp")
        os.replace(final + ".tmp", final)
        print(f"Saved {final} ({len(recs)} rows, {len(missing[split])} without image)", flush=True)

    progress["runs"][-1]["finished"] = dt.datetime.now().isoformat(timespec="seconds")
    write_json(PROGRESS, progress)
    print("All splits done.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()
    plan() if a.plan else run()
