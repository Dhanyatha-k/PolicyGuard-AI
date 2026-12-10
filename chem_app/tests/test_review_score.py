"""Synthetic checks that the provisional review score follows its documented rule (no models loaded).

  .venv\\Scripts\\python.exe -m chem_app.tests.test_review_score
"""
import sys

from chem_app.prep_text_video.text_video_fusion_v2 import fuse_v2
from chem_app.review_score import compute_review_score

R = []
TH = {"hate": 0.31, "insult": 0.35, "humiliate": 0.38, "violence": 0.25, "dehumanize": 0.3}


def check(n, c):
    R.append(bool(c)); print(f"[{'PASS' if c else 'FAIL'}] {n}")


def model_out(threat=(0.9, 0.05, 0.05), harm=None, gh=0.0):
    harm = harm or {}
    hh = {h: {"probability": harm.get(h, 0.05), "threshold": t, "detected": harm.get(h, 0.05) >= t} for h, t in TH.items()}
    p = dict(zip(("non", "implicit", "explicit"), threat)); top = max(p, key=p.get)
    cats = ([{"category": f"{top} threat", "probability": p[top]}] if top != "non" else []) + \
           [{"category": h, "probability": v["probability"], "threshold": v["threshold"]} for h, v in hh.items() if v["detected"]]
    return {"prediction": "HARMFUL_LANGUAGE" if cats else "NO_HARMFUL_LANGUAGE", "categories": cats,
            "threat": {"probabilities": p, "predicted": top}, "harm_heads": hh,
            "gender_hate": {"probability": gh, "threshold": 0.32, "detected": gh >= 0.32}, "targets_detected": []}


def run(p_video, out, video_failed=False):
    src = [{"source": "ocr", "status": "analyzed", "segments": [{"text": "x", "start_s": 1.0, "end_s": 2.0, "result": out}]}] if out else \
          [{"source": "ocr", "status": "no_text_found", "segments": []}]
    v = {"status": "failed", "error": "codec"} if video_failed else \
        ({"status": "analyzed", "result": {"harmful_probability": p_video, "threshold": 0.23}} if p_video is not None else None)
    f = fuse_v2(v, src)
    return compute_review_score(f, {"result": {"sources": src}})


r = run(0.942, model_out((0.003, 0.0, 0.997)))
check(f"anomaly + threat -> HIGH RISK, 70..100 (got {r['score']})", r["verdict"] == "HIGH RISK" and 70 <= r["score"] <= 100)
check("HIGH score = 70 + 30*max(e)", r["score"] == round(70 + 30 * max((0.942 - .23) / .77, (0.997 - 1 / 3) / (2 / 3))))
r = run(0.109, model_out(harm={"hate": 0.94}))
check(f"normal + hate -> MODERATE, 40..69 (got {r['score']})", r["verdict"] == "MODERATE RISK" and 40 <= r["score"] <= 69
      and r["review_type"] == "Text-based harmful content")
r = run(0.881, model_out())
check(f"anomaly + harmless -> MODERATE visual review (got {r['score']})", r["verdict"] == "MODERATE RISK"
      and r["review_type"] == "Visual anomaly review" and r["score"] == round(40 + 29 * (0.881 - .23) / .77))
r = run(0.04, model_out())
check(f"normal + harmless -> LOW RISK 0..24 (got {r['score']})", r["verdict"] == "LOW RISK" and 0 <= r["score"] <= 24)
r = run(0.04, None)
check(f"no text found -> LOW RISK, missing listed (got {r['score']})", r["verdict"] == "LOW RISK" and any("Missing" in s for s in r["steps"]))
r = run(None, model_out(harm={"hate": 0.5}), video_failed=True)
check("video failed + harmful text -> MODERATE, cannot corroborate", r["verdict"] == "MODERATE RISK" and any("unavailable" in s for s in r["steps"]))
r = run(None, None, video_failed=True)
check("nothing ran -> NOT ANALYSED, no score", r["verdict"] == "NOT ANALYSED" and r["score"] is None)
r = run(1.0, None)
check("single modality can never reach HIGH (max anomaly alone = 69)", r["score"] == 69)
r = run(0.2299, model_out())
check("just under video threshold stays LOW (<=24)", r["verdict"] == "LOW RISK" and r["score"] <= 24)
check("never presented as probability", r["is_probability"] is False and r["calibrated"] is False and "not a probability" in r["disclaimer"])
print(f"\n{sum(R)}/{len(R)} checks passed"); sys.exit(0 if all(R) else 1)
