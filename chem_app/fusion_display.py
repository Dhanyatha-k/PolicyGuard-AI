"""
Dashboard view for a Fusion V2 assessment (video and/or text-model analyses). New file, 2026-12-09.

Used only when Fusion V2 ran (a video was submitted, or text was analysed by the unified text model).
Text + image without video keeps the existing ALIGN view from chem_app/decision.py unchanged.
Video GAT is shown as visual-anomaly evidence (ANOMALY / NORMAL), never as HARMFUL / SAFE.
"""

from __future__ import annotations

from typing import Any, Dict, List

TONE = {"HIGH_PRIORITY": "harmful", "VISUAL_ANOMALY": "elevated", "TEXT_HARMFUL": "elevated",
        "NO_DETECTED_SIGNALS": "neutral", "NOT_ANALYZED": "neutral"}
VERDICT_WORD = {"HIGH_PRIORITY": "HIGH PRIORITY", "VISUAL_ANOMALY": "VISUAL ANOMALY",
                "TEXT_HARMFUL": "TEXT-BASED HARMFUL CONTENT", "NO_DETECTED_SIGNALS": "NO DETECTED SIGNALS",
                "NOT_ANALYZED": "NOT ANALYSED"}


def _pct(p: float) -> str:
    return f"{100 * p:.2f}%" if 0 < p < 0.01 else f"{100 * p:.1f}%"


def build_fusion_display(fusion: Dict[str, Any], results: Dict[str, Dict[str, Any]], submitted: List[str],
                         text: str, review: Dict[str, Any] = None) -> Dict[str, Any]:
    d = _build(fusion, results, submitted, text)
    if review:  # provisional 0-100 review score + final verdict (2026-12-10)
        tone = {"HIGH RISK": "harmful", "MODERATE RISK": "elevated", "HARMFUL": "harmful",
                "SAFE": "safe"}.get(review["verdict"], "neutral")
        d.update(review_score=review, verdict=review["verdict"], tone=tone, headline=review["review_type"],
                 policy_status=review["verdict"])
        d["risk"][0] = {"label": "CHEM Assessment", "status": review["verdict"], "tone": tone,
                        "score": None if review["score"] is None else review["score"] / 100.0, "threshold": None,
                        "score_text": "–" if review["score"] is None else f"{review['score']:.1f}/100"}
        d["graph"]["center"] = {"label": "Content", "status": review["verdict"], "tone": tone}
        if review.get("explanation"):  # dominant + boost score: no outdated decision-table / 70-30 wording
            d["summary"] = review["explanation"]
            d["policy_status"] = review["verdict"]
            keep = [b for b in d["bullets"] if b != fusion.get("provisional_note")]
            d["bullets"] = [review["explanation"], "How the verdict was reached: " + " ".join(review["steps"])] \
                + keep + ([review["ranking_note"]] if review.get("ranking_note") else []) + [review["disclaimer"]]
        else:
            d["bullets"] = ["How the verdict was reached: " + " ".join(review["steps"])] + d["bullets"]
    return d


def _build(fusion: Dict[str, Any], results: Dict[str, Dict[str, Any]], submitted: List[str],
           text: str) -> Dict[str, Any]:
    v, t = fusion["modalities"]["video"], fusion["modalities"]["text"]
    ti = results.get("text_image") or {}
    align = ti.get("result") if ti.get("status") == "analyzed" else None

    risk = [{"label": "CHEM Assessment", "status": VERDICT_WORD[fusion["outcome"]], "tone": TONE[fusion["outcome"]],
             "score": None, "threshold": None}]
    if v["available"]:
        risk.append({"label": "Video GAT (visual anomaly)", "status": v["label"],
                     "tone": "elevated" if v["anomaly"] else "safe",
                     "score": v["anomaly_probability"], "threshold": v["threshold"]})
    elif v["status"] != "not_submitted":
        risk.append({"label": "Video GAT (visual anomaly)", "status": "FAILED", "tone": "neutral",
                     "score": None, "threshold": None})
    if t["available"]:
        if t["categories"]:
            for c in t["categories"][:4]:
                risk.append({"label": f"Text: {c['category']}", "status": "DETECTED", "tone": "harmful",
                             "score": c["probability"], "threshold": c.get("threshold")})
        else:
            risk.append({"label": "Text model", "status": "NO HARMFUL LANGUAGE", "tone": "safe",
                         "score": None, "threshold": None})
    else:
        risk.append({"label": "Text model", "status": t["status"].replace("_", " ").upper(), "tone": "neutral",
                     "score": None, "threshold": None})
    if align:
        risk.append({"label": "ALIGN (text + image)" if text else "ALIGN (image)", "status": align["prediction"],
                     "tone": "harmful" if align["prediction"] == "HARMFUL" else "safe",
                     "score": align["harmful_probability"], "threshold": align["threshold"]})

    bullets = list(fusion["reasons"])
    if align:
        rel = ">=" if align["prediction"] == "HARMFUL" else "<"
        bullets.append(f"ALIGN ({'text + image' if text else 'image'}), reported separately and not part of Fusion V2: "
                       f"{align['prediction']}, P {_pct(align['harmful_probability'])} {rel} {align['threshold']}.")
    if "audio" in submitted:
        bullets.append("Audio was not analysed: audio is out of scope.")
    bullets.append(fusion["provisional_note"])

    def node(mod: str) -> Dict[str, Any]:
        if mod == "video":
            if v["status"] == "not_submitted":
                return {"submitted": False, "status": "NOT_SUBMITTED", "caption": "not submitted"}
            if not v["available"]:
                return {"submitted": True, "status": "ERROR", "caption": "Video GAT failed"}
            return {"submitted": True, "status": v["label"],
                    "caption": f"Video GAT: {v['label']} {_pct(v['anomaly_probability'])}",
                    "annotation": "visual anomaly evidence (not hate/threat)"}
        if mod == "text":
            ocr = next((s for s in t["sources"] if s["source"] == "ocr"), None)
            typed = next((s for s in t["sources"] if s["source"] == "typed"), None)
            if not (ocr or typed):
                return {"submitted": "text" in submitted, "status": "NOT_SUBMITTED", "caption": "no text"}
            if t["available"]:
                st = "HARMFUL_LANGUAGE" if t["harmful"] else "NO_HARMFUL_LANGUAGE"
                src = " + ".join(s["source"] for s in t["sources"] if s["status"] == "analyzed")
                cap = (t["categories"][0]["category"] if t["harmful"] else "no harmful language")
                return {"submitted": True, "status": st, "caption": f"Text model ({src}): {cap}"}
            return {"submitted": True, "status": "NOT_ANALYZED", "caption": t["status"].replace("_", " ")}
        if mod == "image":
            if "image" not in submitted:
                return {"submitted": False, "status": "NOT_SUBMITTED", "caption": "not submitted"}
            if align:
                return {"submitted": True, "status": align["prediction"],
                        "caption": f"ALIGN: {align['prediction']} {_pct(align['harmful_probability'])}"}
            return {"submitted": True, "status": "NOT_ANALYZED", "caption": "not analysed"}
        if "audio" in submitted:
            return {"submitted": True, "status": "UNAVAILABLE", "caption": "out of scope"}
        return {"submitted": False, "status": "NOT_SUBMITTED", "caption": "not submitted"}

    graph = {"center": {"label": "Content", "status": VERDICT_WORD[fusion["outcome"]], "tone": TONE[fusion["outcome"]]},
             "nodes": {m: node(m) for m in ("text", "image", "video", "audio")},
             "pair_link": bool(align and text)}

    return {"title": "CHEM Assessment", "fusion_view": True, "verdict": VERDICT_WORD[fusion["outcome"]],
            "tone": TONE[fusion["outcome"]], "risk_level": fusion["risk_level"],
            "policy_status": f"RISK: {fusion['risk_level']}", "headline": fusion["headline"],
            "summary": fusion["explanation"], "bullets": bullets,
            "cards": {"text_image": "image" in submitted, "video": False, "audio": "audio" in submitted},
            "risk": risk, "graph": graph, "fusion": fusion}
