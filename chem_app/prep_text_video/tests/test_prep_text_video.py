"""
Tests for chem_app.prep_text_video (2026-12-09).

* Fusion: synthetic model outputs only (no model is loaded, no dataset is read).
* Frame extractor: a synthetic 6 s video generated into a temporary folder, plus an optional
  real validation clip passed with --val-video (output written to --val-out, never overwritten).
Runs single-threaded at BELOW_NORMAL priority.

  .venv\\Scripts\\python.exe -m chem_app.prep_text_video.tests.test_prep_text_video [--val-video X --val-out Y]
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile

from chem_app.prep_text_video.frame_extractor import extract_frames, lower_own_priority
from chem_app.prep_text_video.text_video_fusion import FusionInputError, fuse

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not cond else ""))


def vid(p, thr=0.23):
    return {"harmful_probability": p, "threshold": thr, "prediction": "IGNORED"}


TH = {"hate": 0.4, "insult": 0.5, "humiliate": 0.45, "violence": 0.35, "dehumanize": 0.3}


def txt(src, threat=(0.9, 0.05, 0.05), mhs=None, th=TH):
    out = {"model_id": "synthetic", "threat_probs": dict(zip(("non", "implicit", "explicit"), threat))}
    if mhs is not None:
        out["mhs_probs"], out["mhs_thresholds"] = mhs, th
    return {"source": src, "text": "synthetic", "output": out}


LOW = {h: 0.05 for h in TH}


def fusion_tests():
    r = fuse()
    check("nothing analysed -> NOT_ANALYZED", r["outcome"] == "NOT_ANALYZED" and r["signals"] == [])

    r = fuse(vid(0.10))
    check("video below its threshold -> NO_SIGNAL_FIRED, label NORMAL",
          r["outcome"] == "NO_SIGNAL_FIRED" and r["signals"][0]["label"] == "NORMAL")
    r = fuse(vid(0.23))
    check("video at threshold (>=) -> FLAG_FOR_REVIEW, label ANOMALY",
          r["outcome"] == "FLAG_FOR_REVIEW" and r["signals"][0]["label"] == "ANOMALY")
    check("video label is never HARMFUL/SAFE",
          all(s["label"] not in ("HARMFUL", "SAFE") for s in fuse(vid(0.9))["signals"] + fuse(vid(0.0))["signals"]))
    check("video 'prediction' field is ignored; own threshold used",
          fuse(vid(0.30, thr=0.5))["outcome"] == "NO_SIGNAL_FIRED")

    r = fuse(None, [txt("typed", (0.2, 0.7, 0.1), LOW)])
    check("text implicit threat fires alone", r["outcome"] == "FLAG_FOR_REVIEW"
          and [s["signal"] for s in r["fired_signals"]] == ["text_threat"]
          and r["fired_signals"][0]["label"] == "IMPLICIT")
    r = fuse(vid(0.05), [txt("ocr_subtitle", mhs=dict(LOW, violence=0.36))])
    check("OCR MHS violence just over its own threshold fires; video stays NORMAL",
          r["outcome"] == "FLAG_FOR_REVIEW" and [s["signal"] for s in r["fired_signals"]] == ["text_mhs_violence"]
          and r["signals"][0]["label"] == "NORMAL")
    r = fuse(vid(0.05), [txt("ocr_subtitle", mhs=dict(LOW, violence=0.34))])
    check("MHS head just under its threshold does not fire", r["outcome"] == "NO_SIGNAL_FIRED")
    r = fuse(vid(0.8), [txt("typed", (0.1, 0.1, 0.8), LOW), txt("ocr_full_frame", mhs=dict(LOW, hate=0.9))])
    check("several signals fire -> each listed with its own source",
          sorted((s["signal"], s["source"]) for s in r["fired_signals"]) ==
          [("text_mhs_hate", "ocr_full_frame"), ("text_threat", "typed"), ("video_anomaly", "video")])
    check("no combined/averaged score is produced", r["combined_score"] is None)
    check("each signal keeps its own threshold",
          {s["signal"]: s["threshold"] for s in r["signals"] if s["source"] != "typed"}.get("text_mhs_hate") == 0.4
          and r["signals"][0]["threshold"] == 0.23)
    check("rule is labelled provisional / not validated",
          r["rule_status"].startswith("PROVISIONAL") and "not validated" in r["rule_status"])
    r = fuse(vid(0.1), [txt("typed", (0.6, 0.3, 0.1), LOW), txt("ocr_subtitle", (0.95, 0.03, 0.02), LOW)])
    check("all sources under threshold -> NO_SIGNAL_FIRED", r["outcome"] == "NO_SIGNAL_FIRED"
          and r["sources_analysed"] == ["video", "typed", "ocr_subtitle"])

    bad = [
        ("probability > 1", lambda: fuse(vid(1.2))),
        ("NaN probability", lambda: fuse(vid(float("nan")))),
        ("threat probs not summing to 1", lambda: fuse(None, [txt("typed", (0.5, 0.5, 0.5))])),
        ("unknown source", lambda: fuse(None, [txt("audio_transcript")])),
        ("MHS head without threshold", lambda: fuse(None, [txt("typed", mhs=LOW, th={"hate": 0.4})])),
        ("text entry without output", lambda: fuse(None, [{"source": "typed", "text": "x"}])),
    ]
    for name, fn in bad:
        try:
            fn()
            check(f"rejects {name}", False, "no error raised")
        except FusionInputError:
            check(f"rejects {name}", True)


def make_synthetic_video(path, seconds=6, fps=10, w=320, h=240):
    import cv2
    import numpy as np
    wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    for i in range(seconds * fps):
        fr = np.full((h, w, 3), (i * 4) % 255, np.uint8)
        cv2.putText(fr, f"sub {i // fps}", (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        wr.write(fr)
    wr.release()


def extractor_tests(val_video=None, val_out=None):
    with tempfile.TemporaryDirectory(prefix="chem_prep_tv_") as td:
        v = os.path.join(td, "synthetic.avi")
        make_synthetic_video(v)
        out = os.path.join(td, "out")
        m = extract_frames(v, out, fps=1.0)
        check("1 fps on a 6 s video -> 6 frames", m["frames_saved"] == 6, m["frames_saved"])
        rows = list(csv.DictReader(open(os.path.join(m["output_dir"], "frames_index.csv"), encoding="utf-8")))
        check("index times are 0..5 s", [float(r["time_s"]) for r in rows] == [0, 1, 2, 3, 4, 5])
        check("full + strip PNGs exist for every row", all(
            os.path.isfile(os.path.join(m["output_dir"], r[k])) for r in rows for k in ("full_png", "subtitle_strip_png")))
        import cv2
        s = cv2.imread(os.path.join(m["output_dir"], rows[0]["subtitle_strip_png"]))
        check("subtitle strip is the bottom 30% (72 of 240 rows)", s is not None and s.shape[:2] == (72, 320),
              None if s is None else s.shape)
        try:
            extract_frames(v, out, fps=1.0)
            check("refuses to overwrite an existing output folder", False, "no error")
        except FileExistsError:
            check("refuses to overwrite an existing output folder", True)
        m2 = extract_frames(v, os.path.join(td, "out2"), fps=2.0)
        check("2 fps on a 6 s video -> 12 frames", m2["frames_saved"] == 12, m2["frames_saved"])
        try:
            extract_frames(v, os.path.join(td, "out3"), fps=5.0)
            check("rejects fps outside 1-2", False, "no error")
        except ValueError:
            check("rejects fps outside 1-2", True)

    if val_video:
        m = extract_frames(val_video, val_out, fps=1.0)
        check("real val clip extracted without missing frames",
              m["frames_saved"] == m["frames_requested"] and not m["frames_not_decoded"])
        print(f"  val clip: {m['duration_s']} s at {m['source_fps']} fps -> {m['frames_saved']} frames "
              f"in {m['seconds']} s, saved to {m['output_dir']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-video")
    ap.add_argument("--val-out")
    a = ap.parse_args()
    print("priority lowered:", lower_own_priority())
    fusion_tests()
    extractor_tests(a.val_video, a.val_out)
    n_ok = sum(ok for _, ok in RESULTS)
    print(f"\n{n_ok}/{len(RESULTS)} checks passed")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
