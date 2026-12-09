"""
Rebuild a test video from the UCF-Crime PNG frames so Video GAT can be tried in the CHEM frontend.

Facts (checked 2026-12-09, read-only): archive.zip holds 1,900 sequences of 64x64 PNG frames and no video
files. Every sequence is numbered 0, 10, 20, ... (every 10th source frame). Video GAT was trained on these PNGs:
video_train.py picks 16 frames with np.linspace over the sorted frame list, writes an 8 fps MJPG .avi, and
encodes that clip.

This tool writes ALL frames of one VALIDATION sequence (the same video-level split as video_train.py) to a
LOSSLESS .avi (FFV1 codec, 3 fps, so about real time). The CHEM backend then samples the same 16 frames with
np.linspace and applies the single MJPG step itself, so the upload goes through exactly the training preprocessing.

It reads the zip only. Output goes to a NEW folder outside the dataset, and existing files are never overwritten:
    E:\\policy-guard-data\\chem_app_test_videos\\<name>.avi

    .venv\\Scripts\\python.exe -m chem_app.tools.make_ucf_test_video --list          (val sequences)
    .venv\\Scripts\\python.exe -m chem_app.tools.make_ucf_test_video --prefix Train/Robbery/Robbery001_x264
    .venv\\Scripts\\python.exe -m chem_app.tools.make_ucf_test_video --examples      (2 normal + 2 anomaly)
"""

from __future__ import annotations

import argparse
import os
import zipfile

import cv2
import numpy as np

from model import video_train as vt

OUT_DIR = r"E:\policy-guard-data\chem_app_test_videos"
FPS = 3  # frames are every 10th frame of ~30 fps footage


def val_sequences():
    samples = vt._discover_sequences(vt.ZIP_PATH_DEFAULT)
    _, val, _ = vt._make_splits(samples)
    return val


def export(z: zipfile.ZipFile, sample: dict) -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    name = sample["prefix"].replace("/", "__") + ".avi"
    out = os.path.join(OUT_DIR, name)
    if os.path.exists(out):
        print(f"exists, not overwritten: {out}")
        return out
    names = vt._get_sequence_frames(z, sample["prefix"])
    first = cv2.imdecode(np.frombuffer(z.read(names[0]), np.uint8), cv2.IMREAD_COLOR)
    h, w = first.shape[:2]
    tmp = out + ".tmp.avi"
    wr = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"FFV1"), FPS, (w, h))  # lossless, readable by OpenCV
    if not wr.isOpened():
        raise RuntimeError("OpenCV could not open a lossless (FFV1) AVI writer.")
    for n in names:
        wr.write(cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR))
    wr.release()
    os.replace(tmp, out)
    lab = "anomaly (HARMFUL)" if sample["label"] else "normal (SAFE)"
    print(f"wrote {out}  frames={len(names)}  {w}x{h}  {len(names) / FPS:.0f}s  ground truth: {lab}")
    return out


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--prefix")
    g.add_argument("--examples", action="store_true")
    a = ap.parse_args()
    val = val_sequences()
    if a.list:
        for s in val:
            print(s["label"], s["prefix"])
        return
    if a.prefix:
        pick = [s for s in val if s["prefix"] == a.prefix]
        if not pick:
            raise SystemExit("Not a validation sequence (only val sequences are exported). Use --list.")
    else:
        pick = [s for s in val if s["label"] == 0][:2] + [s for s in val if s["label"] == 1][:2]
    with zipfile.ZipFile(vt.ZIP_PATH_DEFAULT) as z:
        for s in pick:
            export(z, s)


if __name__ == "__main__":
    main()
