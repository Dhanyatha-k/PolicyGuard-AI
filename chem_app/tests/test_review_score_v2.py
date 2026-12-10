"""Synthetic checks: weighted provisional score (0.70 text + 0.30 video, threshold-anchored). No models loaded.

  .venv\\Scripts\\python.exe -m chem_app.tests.test_review_score_v2
"""
import sys

from chem_app.prep_text_video.text_video_fusion_v2 import fuse_v2
from chem_app.review_score_v2 import compute_review_score, norm
R = []
TH = {"hate": 0.31, "insult": 0.35, "humiliate": 0.38, "violence": 0.25, "dehumanize": 0.3}


def model_out(threat=(0.9, 0.05, 0.05), harm=None, gh=0.0):
    harm = harm or {}
    hh = {h: {"probability": harm.get(h, 0.05), "threshold": t, "detected": harm.get(h, 0.05) >= t} for h, t in TH.items()}
    p = dict(zip(("non", "implicit", "explicit"), threat)); top = max(p, key=p.get)
    cats = ([{"category": f"{top} threat", "probability": p[top]}] if top != "non" else []) + \
           [{"category": h, "probability": v["probability"], "threshold": v["threshold"]} for h, v in hh.items() if v["detected"]]
    return {"prediction": "HARMFUL_LANGUAGE" if cats else "NO_HARMFUL_LANGUAGE", "categories": cats,
            "threat": {"probabilities": p, "predicted": top}, "harm_heads": hh,
            "gender_hate": {"probability": gh, "threshold": 0.32, "detected": gh >= 0.32}, "targets_detected": []}


def check(n, c):
    R.append(bool(c)); print(f"[{'PASS' if c else 'FAIL'}] {n}")


def run(p_video, out, video_failed=False, text_failed=False):
    if text_failed:
        src = [{"source": "ocr", "status": "failed", "segments": [], "error": "simulated"}]
    elif out:
        src = [{"source": "ocr", "status": "analyzed", "segments": [{"text": "x", "start_s": 1.0, "end_s": 2.0, "result": out}]}]
    else:
        src = [{"source": "ocr", "status": "no_text_found", "segments": []}]
    v = {"status": "failed", "error": "codec"} if video_failed else \
        ({"status": "analyzed", "result": {"harmful_probability": p_video, "threshold": 0.23}} if p_video is not None else None)
    return compute_review_score(fuse_v2(v, src), {"result": {"sources": src}})


check("norm: threshold maps to 50, 0 -> 0, 1 -> 100", norm(0.23, 0.23) == 50 and norm(0, 0.23) == 0 and norm(1, 0.23) == 100)
r = run(0.942, model_out((0.003, 0.0, 0.997)))
T, V = r["components"]["text"]["score"], r["components"]["video"]["score"]
check(f"both available: C = 0.7T + 0.3V ({r['score_exact']})", abs(r["score_exact"] - round(0.7 * T + 0.3 * V, 1)) < 0.11)
check("anomaly + threat -> HIGH RISK", r["verdict"] == "HIGH RISK")
check("contributions reported for both", r["contributions"]["text"] > 0 and r["contributions"]["video"] > 0)
r = run(0.04, model_out(harm={"hate": 0.31}))
check(f"text exactly at threshold, video low -> >= 35 MODERATE ({r['score_exact']})", r["verdict"] == "MODERATE RISK")
r = run(0.04, model_out())
check(f"normal + harmless -> LOW ({r['score_exact']})", r["verdict"] == "LOW RISK")
r = run(None, None, video_failed=True)
check("nothing -> NOT ANALYSED, no score", r["score"] is None and r["verdict"] == "NOT ANALYSED")
r = run(0.881, None)
check(f"no text found: NOT zero-filled, combined = video score ({r['score_exact']})",
      r["weights"] == {"video": 1.0} and r["score_exact"] == r["components"]["video"]["score"] and any("NOT scored as 0" in s for s in r["steps"]))
r = run(0.881, None, text_failed=True)
check("text model failed: renormalised to video, failure disclosed", r["weights"] == {"video": 1.0} and any("failed" in s.lower() for s in r["steps"]))
r = run(None, model_out(harm={"hate": 0.9}), video_failed=True)
check("video failed: combined = text score, disclosed", r["weights"] == {"text": 1.0} and any("Video GAT failed" in s for s in r["steps"]))
check("labelled provisional heuristic, not probability", r["is_probability"] is False and "PROVISIONAL HEURISTIC" in r["label"])
print(f"\n{sum(R)}/{len(R)} checks passed"); sys.exit(0 if all(R) else 1)
