"""
OpenCV frame extractor for a future OCR step (subtitles and on-screen text).

Standalone and unconnected: it does not import or change Video GAT, ALIGN or the app.
Video GAT keeps its own 16-frame sampling; this tool samples separately, at a fixed rate.

What it does, per video:
  * samples frames at --fps (1 or 2 frames per second of video time, default 1)
  * saves the full frame        -> <out>/<video_stem>/full/t000012.000s.png
  * saves a bottom subtitle strip -> <out>/<video_stem>/subtitle_strip/t000012.000s.png
    (bottom --strip-fraction of the frame, default 0.30)
  * writes <out>/<video_stem>/frames_index.csv and extraction_meta.json

Safety:
  * refuses to write into an output folder for a video that already exists (never overwrites)
  * reads the video only; writes PNGs (lossless) so later OCR sees exactly the decoded pixels
  * runs single-threaded (cv2.setNumThreads(1)) and lowers its own Windows process priority
    to BELOW_NORMAL, so it does not compete with other CPU jobs
  * no FFmpeg, no OCR, no audio: OpenCV only

Usage:
  .venv\\Scripts\\python.exe -m chem_app.prep_text_video.frame_extractor ^
      --video <path.avi|mp4> --out E:\\policy-guard-data\\chem_frame_extraction_v1 --fps 1
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

ALLOWED_FPS = (1.0, 2.0)


def lower_own_priority() -> bool:
    """Set this process to BELOW_NORMAL priority on Windows. Returns True if it was applied."""
    if os.name != "nt":
        try:
            os.nice(10)
            return True
        except Exception:
            return False
    try:
        import ctypes
        BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        k32.SetPriorityClass.restype = wintypes.BOOL
        return bool(k32.SetPriorityClass(k32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS))
    except Exception:
        return False


def _timestamps(duration_s: float, fps: float) -> List[float]:
    """Sample times 0, 1/fps, 2/fps, ... strictly before the end of the video."""
    step = 1.0 / fps
    n = int(duration_s / step) + 1
    return [round(i * step, 3) for i in range(n) if i * step < duration_s] or [0.0]


def extract_frames(video_path: str, out_root: str, fps: float = 1.0, strip_fraction: float = 0.30,
                   max_frames: Optional[int] = None) -> Dict[str, Any]:
    import cv2

    if fps not in ALLOWED_FPS:
        raise ValueError(f"fps must be one of {ALLOWED_FPS} (agreed sampling: 1-2 frames per second)")
    if not 0.05 <= strip_fraction <= 0.6:
        raise ValueError("strip_fraction must be between 0.05 and 0.6")
    if not os.path.isfile(video_path):
        raise FileNotFoundError(video_path)

    stem = os.path.splitext(os.path.basename(video_path))[0]
    vdir = os.path.join(out_root, stem)
    if os.path.exists(vdir):
        raise FileExistsError(f"Output folder already exists, refusing to overwrite: {vdir}")

    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("The video could not be opened (unsupported codec or corrupt file).")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if src_fps <= 0 or total <= 0:
        cap.release()
        raise ValueError("Video reports no frame rate or frame count; cannot map frames to time.")
    duration = total / src_fps

    # Map each sample time to a source frame index, then read sequentially (robust for codecs
    # whose seeking is inexact) and keep only the wanted indices.
    times = _timestamps(duration, fps)
    if max_frames is not None:
        times = times[:max_frames]
    wanted: Dict[int, float] = {}
    for t in times:
        wanted.setdefault(min(total - 1, int(round(t * src_fps))), t)

    os.makedirs(os.path.join(vdir, "full"))
    os.makedirs(os.path.join(vdir, "subtitle_strip"))
    rows: List[Dict[str, Any]] = []
    t0 = time.time()
    idx, last = 0, max(wanted)
    ok, frame = cap.read()
    while ok and idx <= last:
        if idx in wanted:
            t = wanted[idx]
            h, w = frame.shape[:2]
            y0 = int(round(h * (1.0 - strip_fraction)))
            name = f"t{t:010.3f}s.png"
            full_p = os.path.join(vdir, "full", name)
            strip_p = os.path.join(vdir, "subtitle_strip", name)
            if not (cv2.imwrite(full_p, frame) and cv2.imwrite(strip_p, frame[y0:h, :])):
                raise IOError(f"Failed to write frame at {t}s")
            rows.append({"time_s": t, "source_frame": idx, "width": w, "height": h,
                         "strip_y0": y0, "full_png": os.path.relpath(full_p, vdir),
                         "subtitle_strip_png": os.path.relpath(strip_p, vdir)})
        idx += 1
        ok, frame = cap.read()
    cap.release()

    missing = sorted(set(wanted) - {r["source_frame"] for r in rows})
    with open(os.path.join(vdir, "frames_index.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["time_s"])
        wr.writeheader()
        wr.writerows(rows)
    meta = {
        "tool": "chem_app.prep_text_video.frame_extractor", "video": os.path.abspath(video_path),
        "source_fps": round(src_fps, 3), "source_frames": total, "duration_s": round(duration, 3),
        "sample_fps": fps, "strip_fraction": strip_fraction, "frames_saved": len(rows),
        "frames_requested": len(wanted), "frames_not_decoded": missing,
        "seconds": round(time.time() - t0, 2), "purpose": "input for a future OCR step; not used by any model",
    }
    with open(os.path.join(vdir, "extraction_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    meta["output_dir"] = vdir
    return meta


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True, help="root folder; a sub-folder per video is created")
    ap.add_argument("--fps", type=float, default=1.0, choices=ALLOWED_FPS)
    ap.add_argument("--strip-fraction", type=float, default=0.30)
    ap.add_argument("--max-frames", type=int, default=None)
    a = ap.parse_args(argv)
    lowered = lower_own_priority()
    meta = extract_frames(a.video, a.out, a.fps, a.strip_fraction, a.max_frames)
    meta["priority_lowered"] = lowered
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
