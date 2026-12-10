"""
Fusion V2: PROVISIONAL decision-level late fusion of Video GAT and the unified text model (2026-12-09).

Status: a hand-written decision table. NOT trained, NOT calibrated, NOT validated. No paired video+text
harm labels exist in this project, so its accuracy is unknown and must not be reported as a model metric.

Rules (user-approved, 2026-12-09):
  1. video ANOMALY + harmful text      -> HIGH_PRIORITY        "High priority: corroborated evidence"
  2. video ANOMALY + no harmful text   -> VISUAL_ANOMALY       "Visual anomaly: review required"
  3. video NORMAL  + harmful text      -> TEXT_HARMFUL         "Text-based harmful content"
  4. video NORMAL  + no harmful text   -> NO_DETECTED_SIGNALS  "No detected signals (not guaranteed safe)"
  5. a modality that failed / was not provided / found no text is reported as such, never as SAFE.
     Only the modalities that actually produced output decide the row of the table.

Principles:
  * Video GAT is the visual-anomaly evidence (UCF-Crime NORMAL vs ANOMALY, own threshold 0.23 from its checkpoint).
    It is never described as hate / threat detection.
  * The text model reports harmful-language categories with its own trainer thresholds.
  * No score from one model is averaged with, or rescaled by, the other. There is no combined score.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

VERSION = "fusion_v2"
PROVISIONAL_NOTE = ("Provisional decision-level fusion: a fixed rule table, not trained, not calibrated and not "
                    "validated (no paired video+text harm labels exist). Each model keeps its own threshold; "
                    "scores are never averaged.")

OUTCOMES = {
    "HIGH_PRIORITY": {"risk_level": "HIGH", "headline": "High priority: corroborated evidence"},
    "VISUAL_ANOMALY": {"risk_level": "ELEVATED", "headline": "Visual anomaly: review required"},
    "TEXT_HARMFUL": {"risk_level": "ELEVATED", "headline": "Text-based harmful content"},
    "NO_DETECTED_SIGNALS": {"risk_level": "LOW", "headline": "No detected signals (not guaranteed safe)"},
    "NOT_ANALYZED": {"risk_level": "UNKNOWN", "headline": "Not analysed: no model produced an output"},
}

VIDEO_MEANING = ("Video GAT is a visual anomaly detector trained on UCF-Crime surveillance footage "
                 "(normal activity vs crime-like anomaly). It does not detect hate speech or threats.")


def _fmt_t(t: Optional[float]) -> str:
    if t is None:
        return ""
    t = float(t)
    return f"{int(t // 60)}:{t % 60:04.1f}"


def _video_block(video: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not video or video.get("status") == "not_submitted":
        return {"status": "not_submitted", "available": False, "meaning": VIDEO_MEANING}
    if video.get("status") != "analyzed":
        return {"status": "failed", "available": False, "error": video.get("error") or "Video GAT did not run",
                "meaning": VIDEO_MEANING}
    r = video["result"]
    p, thr = float(r["harmful_probability"]), float(r["threshold"])  # key name is historical: it is P(anomaly)
    anomaly = p >= thr
    top = (r.get("explanation") or {}).get("top_nodes") or []
    return {
        "status": "analyzed", "available": True, "model": r.get("model_full_name") or "Video GAT",
        "label": "ANOMALY" if anomaly else "NORMAL", "anomaly": anomaly,
        "anomaly_probability": round(p, 4), "threshold": thr,
        "threshold_origin": "Video GAT checkpoint (chosen on its validation split)",
        "decision_rule": f"ANOMALY if P(anomaly) >= {thr}",
        "video": r.get("video"), "top_attention": top,
        "meaning": VIDEO_MEANING,
    }


def _text_block(text_sources: List[Dict[str, Any]]) -> Dict[str, Any]:
    """text_sources: [{"source": "typed"|"ocr", "status": "analyzed"|"no_text_found"|"failed"|"disabled",
                       "segments": [{"text", "start_s", "end_s", "result": <wrapper output>}], "error", "details"}]"""
    sources = []
    best: Dict[str, Dict[str, Any]] = {}
    analysed_any = False
    for src in text_sources or []:
        st = src.get("status")
        entry = {"source": src.get("source"), "status": st, "error": src.get("error"),
                 "details": src.get("details"), "segments": []}
        if st == "analyzed":
            analysed_any = True
            for seg in src.get("segments") or []:
                res = seg["result"]
                entry["segments"].append({
                    "text": seg.get("text"), "start_s": seg.get("start_s"), "end_s": seg.get("end_s"),
                    "prediction": res["prediction"],
                    "categories": res["categories"], "threat": res["threat"],
                    "targets_detected": res.get("targets_detected", []),
                })
                for c in res["categories"]:
                    k = c["category"]
                    if k not in best or c["probability"] > best[k]["probability"]:
                        best[k] = dict(c, source=src.get("source"), text=seg.get("text"),
                                       start_s=seg.get("start_s"), end_s=seg.get("end_s"))
        sources.append(entry)
    harmful = bool(best)
    if analysed_any:
        status = "analyzed"
    elif any(s.get("status") == "no_text_found" for s in text_sources or []):
        status = "no_text_found"
    elif any(s.get("status") == "failed" for s in text_sources or []):
        status = "failed"
    else:
        status = "not_submitted"
    cats = sorted(best.values(), key=lambda c: -c["probability"])
    return {"status": status, "available": analysed_any,
            "label": ("HARMFUL_LANGUAGE" if harmful else "NO_HARMFUL_LANGUAGE") if analysed_any else None,
            "harmful": harmful if analysed_any else None,
            "categories": cats, "sources": sources,
            "model": "Unified text model v2 (toxic-bert + roberta-base, 3 seeds)",
            "meaning": "Harmful-language categories from the unified text model; each head uses its own "
                       "threshold chosen by the trainer on its inner-dev split."}


def _missing(video: Dict[str, Any], text: Dict[str, Any]) -> List[Dict[str, str]]:
    out = []
    if video["status"] == "failed":
        out.append({"modality": "video", "status": "failed", "note": f"Video GAT failed: {video.get('error')}"})
    elif video["status"] == "not_submitted":
        out.append({"modality": "video", "status": "not_submitted", "note": "No video was provided."})
    if text["status"] == "no_text_found":
        out.append({"modality": "text", "status": "no_text_found",
                    "note": "No visible text was found in the video and no caption was typed."})
    elif text["status"] == "failed":
        errs = "; ".join(s["error"] for s in text["sources"] if s.get("error"))
        out.append({"modality": "text", "status": "failed", "note": f"Text branch failed: {errs}"})
    elif text["status"] == "not_submitted":
        out.append({"modality": "text", "status": "not_submitted", "note": "No text was available to analyse."})
    for s in text["sources"]:
        if s["status"] == "failed" and text["status"] == "analyzed":
            out.append({"modality": f"text ({s['source']})", "status": "failed", "note": s.get("error") or "failed"})
    out.append({"modality": "audio", "status": "out_of_scope", "note": "Audio / speech is not analysed."})
    return out


def fuse_v2(video: Optional[Dict[str, Any]], text_sources: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
    v = _video_block(video)
    t = _text_block(text_sources or [])
    anomaly = v["anomaly"] if v["available"] else None
    harmful = t["harmful"] if t["available"] else None

    if anomaly is None and harmful is None:
        outcome = "NOT_ANALYZED"
    elif anomaly and harmful:
        outcome = "HIGH_PRIORITY"
    elif anomaly:
        outcome = "VISUAL_ANOMALY"
    elif harmful:
        outcome = "TEXT_HARMFUL"
    else:
        outcome = "NO_DETECTED_SIGNALS"

    reasons: List[str] = []
    if v["available"]:
        cmp_ = ">=" if v["anomaly"] else "<"
        reasons.append(f"Video GAT: {v['label']} (P(anomaly) {v['anomaly_probability']:.3f} {cmp_} threshold "
                       f"{v['threshold']}). Visual evidence only, not a hate or threat judgement.")
    if t["available"]:
        if t["harmful"]:
            for c in t["categories"][:4]:
                where = f" at {_fmt_t(c['start_s'])}" if c.get("start_s") is not None else ""
                thr = f" >= {c['threshold']}" if "threshold" in c else " (top threat class)"
                reasons.append(f"Text model: {c['category']} in {c['source']} text{where} "
                               f"(P {c['probability']:.3f}{thr}): \"{(c.get('text') or '')[:80]}\"")
        else:
            n = sum(len(s["segments"]) for s in t["sources"])
            reasons.append(f"Text model: no harmful-language category crossed its threshold ({n} text segment(s)).")
    missing = _missing(v, t)
    for m in missing:
        if m["modality"] != "audio":
            reasons.append(f"Missing: {m['note']}")

    o = OUTCOMES[outcome]
    contributing = [m for m, flag in (("video", anomaly), ("text", harmful)) if flag]
    explanation = {
        "HIGH_PRIORITY": "Both modalities independently produced concerning evidence: a visual anomaly and harmful language.",
        "VISUAL_ANOMALY": "Video GAT flagged a visual anomaly. No harmful language was detected"
                          + (" (no text was available)." if not t["available"] else ".")
                          + " This is not a hate or threat finding; a person should review the footage.",
        "TEXT_HARMFUL": "The text model detected harmful language. "
                        + ("Video GAT found the visuals normal; normal visuals do not cancel harmful text."
                           if v["available"] else "The video branch did not produce a result."),
        "NO_DETECTED_SIGNALS": "No model that ran crossed its threshold. This is not a guarantee of safety: "
                               "audio is not analysed, Video GAT only knows surveillance-style anomalies, and "
                               "only visible or typed text is read.",
        "NOT_ANALYZED": "Neither model produced an output, so no assessment is possible.",
    }[outcome]
    return {
        "version": VERSION, "provisional": True, "provisional_note": PROVISIONAL_NOTE,
        "outcome": outcome, "risk_level": o["risk_level"], "headline": o["headline"],
        "explanation": explanation, "contributing_modalities": contributing, "reasons": reasons,
        "modalities": {"video": v, "text": t}, "missing": missing,
        "combined_score": None,
    }
