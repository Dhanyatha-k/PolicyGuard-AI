"""
Conditional OCR for uploaded videos, using the Windows built-in OCR engine (no install).

  frames at config.OCR_SAMPLE_FPS (frame_extractor, OpenCV) -> small frames upscaled for legibility
  -> ocr_windows.ps1 (Windows.Media.Ocr) -> keep lines that look like real text
  -> merge consecutive frames showing the same text into one timed segment
  -> lowercase (OCR text only; config.OCR_LOWERCASE)

Returns {"status": "analyzed" | "no_text_found" | "failed", "segments": [{text, start_s, end_s, raw_text}], ...}.
"no_text_found" means OCR ran and no meaningful text was visible: the text modality is then reported as
unavailable for this video, never as SAFE. Video GAT is not touched: it samples its own frames separately.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import subprocess
import time
from typing import Any, Dict, List

from chem_app import config

PS1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ocr_windows.ps1")
MIN_OCR_HEIGHT = 720  # frames shorter than this are upscaled before OCR (Windows OCR needs ~10 px glyphs)


def _meaningful(line: str) -> bool:
    s = line.strip()
    alnum = sum(ch.isalnum() for ch in s)
    letters = sum(ch.isalpha() for ch in s)
    words = [w for w in re.findall(r"[A-Za-z]{2,}", s)]
    return alnum >= config.OCR_MIN_CHARS and letters >= 0.6 * max(1, len(s.replace(" ", ""))) and len(words) >= 2


def _keep_segment(seg: Dict[str, Any]) -> bool:
    """Drop OCR noise (e.g. a blurry CCTV camera label read as 'hdcc cams' in one frame):
    keep text seen in >= 2 consecutive sampled frames, or a single frame with >= 3 words."""
    return seg["frames"] >= 2 or len(re.findall(r"[A-Za-z]{2,}", seg["raw_text"])) >= 3


def _norm_key(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())


def run_ocr(video_path: str, workdir: str) -> Dict[str, Any]:
    t0 = time.time()
    try:
        import cv2
        from chem_app.prep_text_video.frame_extractor import extract_frames

        prev_threads = cv2.getNumThreads()
        try:
            meta = extract_frames(video_path, os.path.join(workdir, "ocr_frames"), fps=config.OCR_SAMPLE_FPS,
                                  max_frames=config.OCR_MAX_FRAMES)
        finally:
            cv2.setNumThreads(prev_threads)  # extract_frames sets 1 thread; restore for the rest of the process
        vdir = meta["output_dir"]
        import csv
        rows = list(csv.DictReader(open(os.path.join(vdir, "frames_index.csv"), encoding="utf-8")))
        paths = []
        for r in rows:
            p = os.path.join(vdir, r["full_png"])
            im = cv2.imread(p)
            h = im.shape[0]
            if h < MIN_OCR_HEIGHT:
                scale = MIN_OCR_HEIGHT / h
                im = cv2.resize(im, (int(im.shape[1] * scale), MIN_OCR_HEIGHT), interpolation=cv2.INTER_CUBIC)
                p = p[:-4] + "_ocr.png"
                cv2.imwrite(p, im)
            paths.append((float(r["time_s"]), p))
        lst = os.path.join(workdir, "ocr_list.txt")
        with open(lst, "w", encoding="utf-8") as f:
            f.write("\n".join(p for _, p in paths))
        cp = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", PS1,
                             "-ListFile", lst], capture_output=True, timeout=300,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if cp.returncode != 0:
            raise RuntimeError("Windows OCR failed: " + cp.stderr.decode("utf-8", "replace").strip()[:300])
        res = json.loads(cp.stdout.decode("utf-8-sig") or "[]")
        if isinstance(res, dict):
            res = [res]
        by_path = {r["path"]: [str(x) for x in (r.get("lines") or [])] for r in res}

        frames_with_text = 0
        segments: List[Dict[str, Any]] = []
        step = 1.0 / config.OCR_SAMPLE_FPS
        for t, p in paths:
            lines = [ln.strip() for ln in by_path.get(p, []) if _meaningful(ln)]
            if not lines:
                continue
            frames_with_text += 1
            raw = " ".join(lines)
            key = _norm_key(raw)
            last = segments[-1] if segments else None
            if last and abs(t - last["end_s"] - step) < 1e-6 and \
                    difflib.SequenceMatcher(None, key, last["_key"]).ratio() >= 0.85:
                last["end_s"] = t
                last["frames"] += 1
                continue
            segments.append({"_key": key, "raw_text": raw, "text": raw.lower() if config.OCR_LOWERCASE else raw,
                             "start_s": t, "end_s": t, "frames": 1})
        dropped = [s["raw_text"] for s in segments if not _keep_segment(s)]
        segments = [s for s in segments if _keep_segment(s)]
        for s in segments:
            s.pop("_key")
        details = {"engine": "Windows.Media.Ocr (built-in, en-US)", "frames_read": len(paths),
                   "frames_with_text": frames_with_text, "sample_fps": config.OCR_SAMPLE_FPS,
                   "lowercased": config.OCR_LOWERCASE, "dropped_as_noise": dropped,
                   "seconds": round(time.time() - t0, 2)}
        return {"status": "analyzed" if segments else "no_text_found", "segments": segments, "details": details}
    except Exception as exc:
        return {"status": "failed", "segments": [], "error": f"{type(exc).__name__}: {exc}",
                "details": {"seconds": round(time.time() - t0, 2)}}
