"""
OPTION A (user-approved 2026-12-10). New file; replaces review_score_v3 (dominant + boost) in the app.

VERDICT (independent of the combined score; never changed by it):
    HARMFUL if Video GAT says ANOMALY (P(anomaly) >= 0.23, original threshold)
            or the unified text model says HARMFUL_LANGUAGE (its original thresholds / threat argmax);
    SAFE    if every model that produced an output stayed below its own threshold;
    NOT ANALYSED if no model produced an output.

COMBINED RISK RANKING SCORE (/100) - display/ranking only, not a probability of harm, not calibrated:
    V = video score: p < 0.23 -> 50 p / 0.23 ; p >= 0.23 -> 50 + 50 (p - 0.23) / 0.77
    T = severity-aware text score (max over text segments):
          text model detected harmful language -> T = 50 + 50 * severity
          otherwise                            -> T = strongest threshold-normalised confidence, capped at 49.9
          severity = max(hate severity, threat severity), each in [0, 1]:
            hate severity   = position of the model's own predicted MHS severity (IRT hate_speech_score head)
                              among MHS TRAIN comments the model flags (text_severity_reference_v1.json);
                              used only when an MHS harm head / derived gender-hate fired
            threat severity = P(explicit) / (P(implicit) + P(explicit)); used only when the threat argmax is a threat
                              (measures directness of the threat, not how severe the threatened harm is)
    M = max(V, T), m = min(V, T); C = 0.70 M + 0.30 m.
    One modality unavailable: C = the available score (not zero-filled), disclosed.
"""

from __future__ import annotations

import bisect
import json
import os
from typing import Any, Dict, List, Optional

from chem_app.review_score_v2 import norm

W_MAX, W_MIN = 0.70, 0.30
LABEL = "Combined Risk Ranking Score (/100)"
RANKING_NOTE = "This score combines the relative signals from both modalities. It does not determine the final verdict."
DISCLAIMER = ("Ranking score only: heuristic, not calibrated, not validated and not a probability of harm (no paired "
              "video+text harm labels exist). The verdict comes only from each model's original decision and threshold.")
FORMULA = "M = max(V, T), m = min(V, T), C = 0.70 x M + 0.30 x m"
VIDEO_NOTE = ("Video GAT detects visual anomalies (unusual, crime-like footage in surveillance-style video). "
              "A video-driven HARMFUL means the footage needs human review; it is not proof of hate speech or threats.")
_REF_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "text_severity_reference_v1.json")
_REF: Optional[List[float]] = None


def _ref() -> List[float]:
    global _REF
    if _REF is None:
        with open(_REF_PATH, encoding="utf-8") as f:
            _REF = json.load(f)["quantiles"]
    return _REF


def hate_severity(irt_pred: float) -> float:
    """Fraction of the reference population (model-flagged MHS train comments) at or below this prediction."""
    q = _ref()
    i = bisect.bisect_right(q, float(irt_pred))
    if i <= 0:
        return 0.0
    if i >= len(q):
        return 1.0
    lo, hi = q[i - 1], q[i]
    frac = 0.0 if hi == lo else (float(irt_pred) - lo) / (hi - lo)
    return min(1.0, max(0.0, (i - 1 + frac) / (len(q) - 1)))


def _fmt_t(t):
    return "" if t is None else f" at {int(t // 60)}:{int(t % 60):02d}"


def segment_text_score(r: Dict[str, Any]) -> Dict[str, Any]:
    th = r["threat"]["probabilities"]
    heads = dict(r["harm_heads"]); heads["gender-targeted hate (derived)"] = r["gender_hate"]
    # strongest threshold-normalised confidence (old T) - used below the threshold and for naming the head
    q = max(th["implicit"], th["explicit"])
    cls = "implicit" if th["implicit"] >= th["explicit"] else "explicit"
    cands = [(norm(q, th["non"]) if th["non"] < 1 else 0.0, f"{cls} threat", q, f"P(non-threat) {th['non']:.3f}")]
    cands += [(norm(h["probability"], h["threshold"]), n, h["probability"], str(h["threshold"])) for n, h in heads.items()]
    conf, head, prob, boundary = max(cands, key=lambda c: c[0])
    detected = r.get("prediction") == "HARMFUL_LANGUAGE"
    out = {"head": head, "probability": round(float(prob), 4), "boundary": boundary, "detected": detected,
           "confidence_score": round(conf, 1)}
    if not detected:
        out.update(score=min(conf, 49.9), severity=None, severity_source=None)
        return out
    hate_hit = any(h["detected"] for h in heads.values())
    threat_hit = r["threat"]["predicted"] != "non"
    sev_h = hate_severity(r["severity_irt_pred"]) if hate_hit and r.get("severity_irt_pred") is not None else None
    sev_t = th["explicit"] / max(th["implicit"] + th["explicit"], 1e-9) if threat_hit else None
    parts = {k: v for k, v in (("hate severity", sev_h), ("threat explicitness", sev_t)) if v is not None}
    if parts:
        src, sev = max(parts.items(), key=lambda kv: kv[1])
    else:  # detected but no severity signal available (should not happen); fall back to mid-band, disclosed
        src, sev = "no severity signal (mid-band)", 0.5
    det_cats = [c["category"] for c in r.get("categories", [])]
    out.update(score=50 + 50 * sev, severity=round(sev, 3), severity_source=src,
               hate_severity=None if sev_h is None else round(sev_h, 3),
               threat_explicitness=None if sev_t is None else round(sev_t, 3),
               irt_pred=r.get("severity_irt_pred"), detected_categories=det_cats,
               head=(det_cats[0] if det_cats else head))
    return out


def text_component(text_entry: Optional[Dict[str, Any]], t_block: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not t_block.get("available") or not text_entry:
        return None
    best = None
    for src in text_entry["result"]["sources"]:
        if src.get("status") != "analyzed":
            continue
        for seg in src["segments"]:
            s = segment_text_score(seg["result"])
            s.update(source=src["source"], start_s=seg.get("start_s"), text=seg.get("text"))
            if best is None or s["score"] > best["score"]:
                best = s
    if best is None:
        return None
    best["score"] = round(best["score"], 1)
    best["flagged"] = bool(t_block.get("harmful"))  # original model decision over all text
    return best


def compute_review_score(fusion: Dict[str, Any], text_entry: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    v, tb = fusion["modalities"]["video"], fusion["modalities"]["text"]
    V = None
    if v.get("available"):
        V = {"score": round(norm(v["anomaly_probability"], v["threshold"]), 1), "probability": v["anomaly_probability"],
             "threshold": v["threshold"], "label": v["label"], "flagged": bool(v["anomaly"])}
    T = text_component(text_entry, tb)
    missing = [m for m in fusion["missing"] if m["modality"] != "audio"]

    # ---- verdict: original model decisions only
    v_hit, t_hit = bool(V and V["flagged"]), bool(T and T["flagged"])
    if V is None and T is None:
        verdict = "NOT ANALYSED"
    else:
        verdict = "HARMFUL" if (v_hit or t_hit) else "SAFE"

    # ---- ranking score
    calc = None
    if T and V:
        M, m = max(T["score"], V["score"]), min(T["score"], V["score"])
        C = W_MAX * M + W_MIN * m
        dom = "text" if T["score"] >= V["score"] else "video"
        calc = {"mode": "both", "M": round(M, 1), "m": round(m, 1), "dominant": dom,
                "part_M": round(W_MAX * M, 1), "part_m": round(W_MIN * m, 1), "C": round(C, 1)}
    elif T or V:
        only = T or V
        C = only["score"]
        calc = {"mode": "text_only" if T else "video_only", "M": round(C, 1), "m": None, "dominant": "text" if T else "video",
                "C": round(C, 1)}
    else:
        C = None

    # ---- explanation
    if T and V:
        if v_hit and t_hit:
            explanation = "Both modalities detected concerning signals."
        elif v_hit:
            explanation = "Video GAT crossed its threshold (visual anomaly); the text model did not."
        elif t_hit:
            explanation = "The text model detected harmful language; Video GAT did not cross its threshold."
        else:
            explanation = "Neither modality crossed its decision threshold."
    elif T or V:
        name, other = ("text model", "Video GAT") if T else ("Video GAT", "text model")
        explanation = (f"Only the {name} produced an output ({other} unavailable, not counted as 0). "
                       + ("It crossed its decision threshold." if (v_hit or t_hit) else "It did not cross its decision threshold."))
    else:
        explanation = "No model produced an output."

    if verdict == "HARMFUL":
        if v_hit and t_hit:
            headline = (f"HARMFUL — harmful language ({T['head']}{_fmt_t(T.get('start_s'))}) and a visual anomaly. "
                        "The anomaly is review evidence, not proof of hate or threats.")
        elif t_hit:
            headline = f"HARMFUL — the text model detected harmful language: {T['head']}{_fmt_t(T.get('start_s'))}."
        else:
            headline = ("HARMFUL — Video GAT flagged a visual anomaly: unusual, crime-like footage that needs human "
                        "review. Not proof of hate speech or threats.")
    elif verdict == "SAFE":
        headline = "SAFE — no model crossed its original threshold. Not a guarantee: audio is not analysed."
    else:
        headline = "No model produced an output."

    steps: List[str] = []
    if V:
        steps.append(f"Video GAT: P(anomaly) {V['probability']:.3f} {'>=' if v_hit else '<'} threshold {V['threshold']} -> "
                     f"{V['label']}; video score V = {V['score']:.1f}.")
    if T:
        if T["detected"]:
            steps.append(f"Text model: harmful language detected ({', '.join(T.get('detected_categories') or [T['head']])}); "
                         f"severity {T['severity']:.2f} from {T['severity_source']} -> T = 50 + 50 x {T['severity']:.2f} = {T['score']:.1f}.")
        else:
            steps.append(f"Text model: no category crossed its threshold; strongest {T['head']} -> T = {T['score']:.1f} (< 50).")
    if calc and calc["mode"] == "both":
        steps.append(f"Ranking score: M = {calc['M']:.1f}, m = {calc['m']:.1f}, C = 0.70 x {calc['M']:.1f} + 0.30 x "
                     f"{calc['m']:.1f} = {calc['C']:.1f}.")
    elif calc:
        steps.append(f"Ranking score: only one modality available, C = {calc['C']:.1f} (other not counted as 0).")
    steps.append(f"Verdict (from model decisions only, independent of C): {verdict}.")
    if missing:
        steps.append("Missing or unavailable: " + "; ".join(m["note"] for m in missing))

    return {
        "label": LABEL, "display_label": LABEL, "version": "optionA_v4", "score": None if C is None else round(C, 1),
        "score_exact": None if C is None else round(C, 2), "out_of": 100, "verdict": verdict,
        "verdict_basis": "original model decisions and thresholds (independent of the ranking score)",
        "decisions": {"video": None if V is None else ("ANOMALY" if v_hit else "NORMAL"),
                      "text": None if T is None else ("HARMFUL_LANGUAGE" if t_hit else "NO_HARMFUL_LANGUAGE")},
        "review_type": headline, "explanation": explanation, "ranking_note": RANKING_NOTE,
        "fusion_outcome": fusion["outcome"], "driver": None if calc is None else calc["dominant"],
        "components": {"text": T, "video": V}, "calc": calc, "weights": {"max": W_MAX, "min": W_MIN},
        "video_note": VIDEO_NOTE if V else None, "steps": steps, "formula": FORMULA, "disclaimer": DISCLAIMER,
        "is_probability": False, "calibrated": False, "validated": False,
    }
