"""Synthetic checks for option A (verdict from model decisions; 0.70M + 0.30m ranking score; severity-aware T).

  .venv\\Scripts\\python.exe -m chem_app.tests.test_review_score_v4
"""
import sys

from chem_app.prep_text_video.text_video_fusion_v2 import fuse_v2
from chem_app.review_score_v2 import norm
from chem_app.review_score_v4 import compute_review_score, hate_severity, _ref

R = []
TH = {"hate": 0.31, "insult": 0.35, "humiliate": 0.38, "violence": 0.25, "dehumanize": 0.3}


def check(n, c):
    R.append(bool(c)); print(f"[{'PASS' if c else 'FAIL'}] {n}")


def model_out(threat=(0.9, 0.05, 0.05), harm=None, gh=0.0, irt=-1.0):
    harm = harm or {}
    hh = {h: {"probability": harm.get(h, 0.05), "threshold": t, "detected": harm.get(h, 0.05) >= t} for h, t in TH.items()}
    p = dict(zip(("non", "implicit", "explicit"), threat)); top = max(p, key=p.get)
    cats = ([{"category": f"{top} threat", "probability": p[top]}] if top != "non" else []) + \
           [{"category": h, "probability": v["probability"], "threshold": v["threshold"]} for h, v in hh.items() if v["detected"]]
    return {"prediction": "HARMFUL_LANGUAGE" if cats else "NO_HARMFUL_LANGUAGE", "categories": cats,
            "threat": {"probabilities": p, "predicted": top}, "harm_heads": hh,
            "gender_hate": {"probability": gh, "threshold": 0.32, "detected": gh >= 0.32}, "targets_detected": [],
            "severity_irt_pred": irt}


def run(p_video, out, video_failed=False, text_failed=False):
    if text_failed:
        src = [{"source": "ocr", "status": "failed", "segments": [], "error": "simulated"}]
    elif out:
        src = [{"source": "typed", "status": "analyzed", "segments": [{"text": "x", "start_s": None, "end_s": None, "result": out}]}]
    else:
        src = [{"source": "ocr", "status": "no_text_found", "segments": []}]
    v = {"status": "failed", "error": "codec"} if video_failed else \
        ({"status": "analyzed", "result": {"harmful_probability": p_video, "threshold": 0.23}} if p_video is not None else None)
    return compute_review_score(fuse_v2(v, src), {"result": {"sources": src}})


q = _ref()
check("severity reference loaded, sorted, 1001 quantiles", len(q) == 1001 and all(a <= b for a, b in zip(q, q[1:])))
check("hate_severity monotonic, 0..1", hate_severity(-99) == 0 and hate_severity(99) == 1 and hate_severity(-1) < hate_severity(0.5))

r = run(0.30, model_out())
check(f"weak anomaly + clean text: verdict HARMFUL from Video GAT even though C = {r['score']} < 50",
      r["verdict"] == "HARMFUL" and r["score"] < 50 and r["decisions"]["video"] == "ANOMALY")
V, T = r["components"]["video"]["score"], r["components"]["text"]["score"]
check("C = 0.70 M + 0.30 m exactly", abs(r["score"] - round(0.7 * max(V, T) + 0.3 * min(V, T), 1)) < 0.11)
check("ranking note + label present", r["label"] == "Combined Risk Ranking Score (/100)" and "does not determine the final verdict" in r["ranking_note"])

r = run(0.04, model_out((0.18, 0.0, 0.82), harm={"hate": 0.9}, irt=1.0))
check(f"normal video + harmful text -> HARMFUL (C {r['score']})", r["verdict"] == "HARMFUL" and r["decisions"]["text"] == "HARMFUL_LANGUAGE")
r = run(0.04, model_out())
check(f"normal + clean -> SAFE (C {r['score']})", r["verdict"] == "SAFE")
r = run(0.20, model_out((0.52, 0.1, 0.38), harm={"hate": 0.29}))
check(f"both just below thresholds -> SAFE, verdict not driven by C ({r['score']})", r["verdict"] == "SAFE")

imp = run(None, model_out((0.1, 0.8, 0.1)), video_failed=True)["components"]["text"]
exp = run(None, model_out((0.1, 0.1, 0.8)), video_failed=True)["components"]["text"]
check(f"explicit threat T ({exp['score']}) > implicit threat T ({imp['score']}), both >= 50", exp["score"] > imp["score"] >= 50)
lo = run(None, model_out(harm={"insult": 0.9}, irt=-1.5), video_failed=True)["components"]["text"]
hi = run(None, model_out(harm={"insult": 0.9, "violence": 0.9}, irt=2.0), video_failed=True)["components"]["text"]
check(f"higher predicted severity -> higher T ({hi['score']} > {lo['score']})", hi["score"] > lo["score"] >= 50)
nd = run(None, model_out(threat=(0.6, 0.2, 0.2), harm={"insult": 0.34}), video_failed=True)["components"]["text"]
check(f"not detected -> T < 50 ({nd['score']})", nd["score"] < 50 and not nd["detected"])

r = run(0.881, None)
check("no text: C = V (not zero-filled), disclosed", r["score"] == r["components"]["video"]["score"] and "not counted as 0" in r["explanation"])
r = run(0.881, None, text_failed=True)
check("text model failed: HARMFUL from video, failure disclosed", r["verdict"] == "HARMFUL" and any("failed" in s.lower() for s in r["steps"]))
r = run(None, model_out(harm={"hate": 0.9}, irt=1.0), video_failed=True)
check("video failed: text alone, disclosed", r["calc"]["mode"] == "text_only" and any("Video GAT failed" in s for s in r["steps"]))
r = run(None, None, video_failed=True)
check("nothing -> NOT ANALYSED, no score", r["score"] is None and r["verdict"] == "NOT ANALYSED")
check("never a probability", r["is_probability"] is False and r["calibrated"] is False)
check("video score mapping unchanged (0.23 -> 50)", norm(0.23, 0.23) == 50)
print(f"\n{sum(R)}/{len(R)} checks passed"); sys.exit(0 if all(R) else 1)
