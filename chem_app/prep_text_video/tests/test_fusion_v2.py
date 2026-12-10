"""Synthetic-output tests for Fusion V2 (no model loaded, no dataset read).

  .venv\\Scripts\\python.exe -m chem_app.prep_text_video.tests.test_fusion_v2
"""
import sys

from chem_app.prep_text_video.text_video_fusion_v2 import fuse_v2

R = []


def check(name, cond):
    R.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")


def V(p, thr=0.23):
    return {"status": "analyzed", "result": {"harmful_probability": p, "threshold": thr, "prediction": "IGNORED",
                                             "explanation": {"top_nodes": [{"clip_time_s": 0.5}]}}}


def res(cats):
    return {"prediction": "HARMFUL_LANGUAGE" if cats else "NO_HARMFUL_LANGUAGE", "categories": cats,
            "threat": {"predicted": "non"}, "targets_detected": []}


def T(source, cats, start=None):
    return {"source": source, "status": "analyzed",
            "segments": [{"text": "synthetic", "start_s": start, "end_s": start, "result": res(cats)}]}


HATE = [{"category": "hate", "probability": 0.8, "threshold": 0.31}]
THREAT = [{"category": "explicit threat", "probability": 0.9, "rule": "argmax"}]


def main():
    r = fuse_v2(V(0.9), [T("ocr", HATE, 12.0)])
    check("1 anomaly + harmful text -> HIGH_PRIORITY / HIGH", r["outcome"] == "HIGH_PRIORITY" and r["risk_level"] == "HIGH"
          and r["contributing_modalities"] == ["video", "text"])
    r = fuse_v2(V(0.9), [T("ocr", [], 3.0)])
    check("2 anomaly + clean text -> VISUAL_ANOMALY", r["outcome"] == "VISUAL_ANOMALY")
    r = fuse_v2(V(0.05), [T("typed", THREAT)])
    check("3 normal + harmful text -> TEXT_HARMFUL, category shown", r["outcome"] == "TEXT_HARMFUL"
          and r["modalities"]["text"]["categories"][0]["category"] == "explicit threat"
          and r["modalities"]["video"]["label"] == "NORMAL")
    r = fuse_v2(V(0.05), [T("typed", [])])
    check("4 normal + clean -> NO_DETECTED_SIGNALS (not 'safe')", r["outcome"] == "NO_DETECTED_SIGNALS"
          and "not guaranteed safe" in r["headline"])
    r = fuse_v2(V(0.23), [])
    check("threshold is inclusive (0.23 >= 0.23 -> ANOMALY)", r["modalities"]["video"]["label"] == "ANOMALY")
    r = fuse_v2(V(0.9), [{"source": "ocr", "status": "no_text_found", "details": {"frames_read": 10}}])
    check("anomaly + no visible text -> VISUAL_ANOMALY, text listed as no_text_found",
          r["outcome"] == "VISUAL_ANOMALY" and any(m["status"] == "no_text_found" for m in r["missing"]))
    r = fuse_v2(V(0.05), [{"source": "ocr", "status": "no_text_found"}])
    check("normal + no text -> NO_DETECTED_SIGNALS with text missing", r["outcome"] == "NO_DETECTED_SIGNALS"
          and r["modalities"]["text"]["available"] is False)
    r = fuse_v2({"status": "failed", "error": "codec"}, [T("ocr", HATE, 2.0)])
    check("video failed + harmful text -> TEXT_HARMFUL, video failure reported",
          r["outcome"] == "TEXT_HARMFUL" and any(m["modality"] == "video" and m["status"] == "failed" for m in r["missing"]))
    r = fuse_v2({"status": "failed", "error": "codec"}, [T("ocr", [], 2.0)])
    check("video failed + clean text -> NO_DETECTED_SIGNALS but video failure listed",
          r["outcome"] == "NO_DETECTED_SIGNALS" and any(m["status"] == "failed" for m in r["missing"]))
    r = fuse_v2(V(0.9), [{"source": "ocr", "status": "failed", "error": "OCR engine missing"}])
    check("text failed + anomaly -> VISUAL_ANOMALY, text failure listed",
          r["outcome"] == "VISUAL_ANOMALY" and any(m["modality"] == "text" and m["status"] == "failed" for m in r["missing"]))
    r = fuse_v2({"status": "failed", "error": "x"}, [{"source": "ocr", "status": "failed", "error": "y"}])
    check("both failed -> NOT_ANALYZED", r["outcome"] == "NOT_ANALYZED")
    r = fuse_v2(None, [T("typed", HATE)])
    check("text only -> TEXT_HARMFUL, video not_submitted", r["outcome"] == "TEXT_HARMFUL"
          and r["modalities"]["video"]["status"] == "not_submitted")
    r = fuse_v2(V(0.9), [T("typed", HATE), T("ocr", [{"category": "hate", "probability": 0.95, "threshold": 0.31}], 7.0)])
    check("same category from two sources keeps the strongest with its source + timestamp",
          r["modalities"]["text"]["categories"][0]["source"] == "ocr" and r["modalities"]["text"]["categories"][0]["start_s"] == 7.0)
    check("no combined score; provisional flagged", r["combined_score"] is None and r["provisional"] is True
          and "not validated" in r["provisional_note"])
    allr = [fuse_v2(V(p), [T("ocr", c)]) for p in (0.0, 0.9) for c in ([], HATE)]
    check("Video GAT never labelled HARMFUL/SAFE/hate", all(x["modalities"]["video"]["label"] in ("ANOMALY", "NORMAL") for x in allr)
          and all("not a hate or threat" in x["reasons"][0] for x in allr))
    check("audio always listed out of scope", all(any(m["modality"] == "audio" for m in x["missing"]) for x in allr))
    print(f"\n{sum(R)}/{len(R)} checks passed")
    return 0 if all(R) else 1


if __name__ == "__main__":
    sys.exit(main())
