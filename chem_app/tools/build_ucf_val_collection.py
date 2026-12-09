"""
Build a larger CHEM video test collection from UCF-Crime PNG frame sequences, plus H.264 MP4 previews.

Scope: ONLY the Video GAT VALIDATION sequences (the 322 held out by model/video_train.py _make_splits,
random_state=42). Train sequences would give flattering results, and the UCF "Test" split is the model's test
set, so neither is used. Nothing in the dataset is modified (the zip is opened read-only).

For each sequence:
  avi/<Category>/<Category>__<sequence>.avi   all frames of ONE source video, in the original frame order
                                              (sorted by frame number, the same as video_train._get_sequence_frames),
                                              64x64, lossless FFV1, 3 fps. Uploading it to CHEM gives exactly the
                                              training preprocessing: the backend picks the same 16 frames with
                                              np.linspace and writes the same 8 fps MJPG clip.
  mp4/<Category>/<Category>__<sequence>.mp4   H.264 preview made with OpenCV's Media Foundation encoder (FFmpeg is
                                              not installed). Lossy, so for exact scores upload the AVI.
  index.csv                                   category, label, frames, files, verification, and the model's
                                              probability from the validation graph cache (identical to a live run).

Checks: every AVI is read back. The frame count must equal the PNG count, and the 16 frames the model samples
must be pixel-identical to the source PNGs. Existing files are never overwritten (re-running resumes).

    .venv\\Scripts\\python.exe -m chem_app.tools.build_ucf_val_collection --plan
    .venv\\Scripts\\python.exe -m chem_app.tools.build_ucf_val_collection
    .venv\\Scripts\\python.exe -m chem_app.tools.build_ucf_val_collection --mp4-from E:\\policy-guard-data\\chem_app_test_videos --mp4-to E:\\policy-guard-data\\chem_app_test_videos_mp4
"""

from __future__ import annotations

import argparse
import collections
import csv
import os
import zipfile

import cv2
import numpy as np

from model import video_train as vt

OUT_ROOT = r"E:\policy-guard-data\chem_ucf_val_test_collection"
FPS = 3


def mp4_copy(src_avi: str, dst_mp4: str) -> dict:
    if os.path.exists(dst_mp4):
        return {"mp4": dst_mp4, "mp4_status": "exists"}
    os.makedirs(os.path.dirname(dst_mp4), exist_ok=True)
    cap = cv2.VideoCapture(src_avi)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    tmp = dst_mp4[:-4] + ".tmp.mp4"
    wr = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
    if not wr.isOpened():
        raise RuntimeError("No H.264 encoder available in OpenCV.")
    n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        wr.write(f)
        n += 1
    wr.release()
    cap.release()
    chk = cv2.VideoCapture(tmp)
    fourcc = int(chk.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="replace")
    m = int(chk.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, _ = chk.read()
    chk.release()
    if not ok or m != n:
        os.remove(tmp)
        raise RuntimeError(f"MP4 check failed for {dst_mp4}: frames {m} vs {n}, readable={ok}")
    os.replace(tmp, dst_mp4)
    return {"mp4": dst_mp4, "mp4_status": f"ok ({fourcc}, {m} frames)"}


def export_avi(z: zipfile.ZipFile, prefix: str, out: str) -> dict:
    names = vt._get_sequence_frames(z, prefix)  # one video's frames, sorted by frame number
    if os.path.exists(out):
        return {"frames": len(names), "avi_status": "exists"}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    dec = lambda n: cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
    first = dec(names[0])
    h, w = first.shape[:2]
    tmp = out[:-4] + ".tmp.avi"
    wr = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"FFV1"), FPS, (w, h))
    if not wr.isOpened():
        raise RuntimeError("OpenCV could not open a lossless FFV1 writer.")
    for n in names:
        f = dec(n)
        if f.shape[:2] != (h, w):
            wr.release()
            os.remove(tmp)
            raise RuntimeError(f"Frame size changes inside {prefix}; skipped.")
        wr.write(f)
    wr.release()
    # Verify: same frame count; the 16 frames Video GAT samples are pixel-identical to the PNGs.
    cap = cv2.VideoCapture(tmp)
    m = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    ok, f = cap.read()
    while ok:
        frames.append(f)
        ok, f = cap.read()
    cap.release()
    sel = vt._sample_frame_names(names, vt.NUM_FRAMES)
    idx = [names.index(s) for s in sel]
    same = len(frames) == len(names) and all(np.array_equal(frames[i], dec(names[i])) for i in idx)
    if not same:
        os.remove(tmp)
        raise RuntimeError(f"Verification failed for {prefix} (frames {len(frames)}/{m} vs {len(names)}).")
    os.replace(tmp, out)
    return {"frames": len(names), "avi_status": "ok (frame count + 16 sampled frames pixel-identical)"}


def cached_val_probs(val):
    import torch
    from model.gat_model_pre_v7 import CHEMGraphAttentionNetwork
    cache = torch.load(vt._cache_path(vt.CACHE_DIR_DEFAULT, "val"), map_location="cpu", weights_only=False)
    graphs = cache["graphs"]
    if len(graphs) != len(val) or cache["skipped"]:
        return {}
    ck = torch.load(os.path.join("model", "checkpoints", "baseline_video_gat.pt"), map_location="cpu", weights_only=False)
    m = CHEMGraphAttentionNetwork(dropout=0.3)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    out = {}
    with torch.no_grad():
        for s, g in zip(val, graphs):
            if int(g.y.view(-1)[0]) != int(s["label"]):
                return {}  # order mismatch: do not report
            out[s["prefix"]] = float(torch.exp(m(g.x.float(), g.edge_index))[0, 1])
    return out, float(ck["threshold"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--mp4-from")
    ap.add_argument("--mp4-to")
    a = ap.parse_args()

    if a.mp4_from:
        for f in sorted(os.listdir(a.mp4_from)):
            if f.lower().endswith(".avi"):
                r = mp4_copy(os.path.join(a.mp4_from, f), os.path.join(a.mp4_to, f[:-4] + ".mp4"))
                print(f, "->", r)
        return

    val = vt._make_splits(vt._discover_sequences(vt.ZIP_PATH_DEFAULT))[1]
    by_cat = collections.Counter(s["category"] for s in val)
    print("validation sequences per category:", dict(sorted(by_cat.items())), "total", len(val))
    if a.plan:
        return
    probs, thr = cached_val_probs(val) or ({}, None)
    rows, n_ok = [], collections.Counter()
    with zipfile.ZipFile(vt.ZIP_PATH_DEFAULT) as z:
        for k, s in enumerate(val, 1):
            cat, name = s["category"], s["name"]
            base = f"{cat}__{name}"
            avi = os.path.join(OUT_ROOT, "avi", cat, base + ".avi")
            mp4 = os.path.join(OUT_ROOT, "mp4", cat, base + ".mp4")
            row = {"category": cat, "source_sequence": s["prefix"], "label": s["label"],
                   "ground_truth": "HARMFUL (anomaly)" if s["label"] else "SAFE (normal)", "avi": avi, "mp4": mp4}
            try:
                row.update(export_avi(z, s["prefix"], avi))
                row.update(mp4_copy(avi, mp4))
                p = probs.get(s["prefix"])
                row["videogat_prob_from_cache"] = None if p is None else round(p, 4)
                row["videogat_prediction"] = None if p is None else ("HARMFUL" if p >= thr else "SAFE")
                row["valid"] = True
                n_ok[cat] += 1
            except Exception as exc:
                row.update({"valid": False, "error": str(exc)})
            rows.append(row)
            print(f"[{k}/{len(val)}] {base}: {'ok' if row['valid'] else 'FAILED ' + row['error']}", flush=True)
    keys = ["category", "source_sequence", "label", "ground_truth", "frames", "valid", "videogat_prob_from_cache",
            "videogat_prediction", "avi", "mp4", "avi_status", "mp4_status", "error"]
    idx = os.path.join(OUT_ROOT, "index.csv")
    with open(idx + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(idx + ".tmp", idx)
    print("valid clips per category:", dict(sorted(n_ok.items())), "total", sum(n_ok.values()))
    print("index:", idx)


if __name__ == "__main__":
    main()
