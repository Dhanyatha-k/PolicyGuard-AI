"""Synthetic checks for the approved dominant + boost score with 49.9 cap. No models loaded.

  .venv\\Scripts\\python.exe -m chem_app.tests.test_review_score_v3
"""
import sys

from chem_app.prep_text_video.text_video_fusion_v2 import fuse_v2
from chem_app.review_score_v3 import compute_review_score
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


def boost(M, m):
    return M + 0.3 * m * (100 - M) / 100


r = run(0.881, model_out((0.5, 0.2, 0.3)))
T, V = r["components"]["text"]["score"], r["components"]["video"]["score"]
check(f"strong anomaly + harmless text -> HARMFUL, video-driven ({r['score']})", r["verdict"] == "HARMFUL" and r["driver"] == "video"
      and abs(r["score"] - round(boost(V, T), 1)) < 0.11 and "Not proof of hate" in r["review_type"])
r = run(0.04, model_out((0.18, 0.0, 0.82), harm={"hate": 0.94}))
check(f"normal video + harmful text -> HARMFUL, text-driven ({r['score']})", r["verdict"] == "HARMFUL" and r["driver"] == "text")
r2 = run(0.881, model_out((0.18, 0.0, 0.82), harm={"hate": 0.94}))
check(f"both -> HARMFUL corroborated and higher than text-only ({r2['score']} >= {r['score']})",
      r2["verdict"] == "HARMFUL" and r2["score"] >= r["score"] and "corroborated" in r2["review_type"])
r = run(0.04, model_out((0.5, 0.2, 0.3)))
check(f"normal + harmless -> SAFE ({r['score']})", r["verdict"] == "SAFE" and r["score"] < 50)
r = run(0.207, model_out((0.52, 0.1, 0.38), harm={"hate": 0.29}))
check(f"two sub-threshold scores capped at 49.9 -> SAFE ({r['score']}, capped={r['capped']})",
      r["verdict"] == "SAFE" and r["score"] <= 49.9)
r = run(0.881, None)
check("no text: C = video score, no zero-fill, disclosed", r["score"] == r["components"]["video"]["score"]
      and any("NOT scored as 0" in s for s in r["steps"]))
r = run(0.881, None, text_failed=True)
check("text model failed: video alone, failure disclosed", r["verdict"] == "HARMFUL" and any("failed" in s.lower() for s in r["steps"]))
r = run(None, model_out(harm={"hate": 0.9}), video_failed=True)
check("video failed: text alone, failure disclosed", r["driver"] == "text" and any("Video GAT failed" in s for s in r["steps"]))
r = run(None, None, video_failed=True)
check("nothing -> NOT ANALYSED", r["score"] is None and r["verdict"] == "NOT ANALYSED")
check("never presented as probability", r["is_probability"] is False and "PROVISIONAL HEURISTIC" in r["label"])
print(f"\n{sum(R)}/{len(R)} checks passed"); sys.exit(0 if all(R) else 1)
