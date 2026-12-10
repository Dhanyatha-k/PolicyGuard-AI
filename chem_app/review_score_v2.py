"""
PROVISIONAL HEURISTIC MULTIMODAL RISK SCORE (0-100), weighted version requested by the user (2026-12-10).

NOT calibrated, NOT validated, NOT a probability of harm. No paired video+text harm labels exist, so the
weights, scaling and cut-offs below are design choices that could not be fitted or checked against data.

1. Threshold-anchored normalisation (each model only against its OWN threshold; 50 = its decision boundary):
       p <  thr : s = 50 * p / thr
       p >= thr : s = 50 + 50 * (p - thr) / (1 - thr)
   Video anomaly score V = s(P(anomaly), thr 0.23 from the Video GAT checkpoint). Visual anomaly evidence only.
   Text risk score T = max over text segments and heads of s(head):
       harm heads hate/insult/humiliate/violence/dehumanize and derived gender-targeted hate: s(p, trainer thr)
       threat head (decided by argmax): q = max(P implicit, P explicit), boundary q = P(non):
           q < P(non): s = 50 * q / P(non);   else s = 50 + 50 * (q - P(non)) / (1 - P(non))
2. Combined C = 0.70 * T + 0.30 * V  (both available).
   Missing / failed / no-text modality: NOT zero-filled. Weights are renormalised over the available
   modalities (C = the available modality's score) and the missing one is disclosed.
3. Verdict from C: LOW RISK < 35 <= MODERATE RISK < 65 <= HIGH RISK.
   35 = text exactly at its threshold with video at 0; 50 = both models exactly at their thresholds.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

W_TEXT, W_VIDEO = 0.70, 0.30
CUT_MODERATE, CUT_HIGH = 35.0, 65.0
LABEL = "PROVISIONAL HEURISTIC MULTIMODAL RISK SCORE"
DISCLAIMER = ("Provisional, heuristic score: 0.70 x text risk + 0.30 x video anomaly, each normalised against its own "
              "model threshold (50 = that model's decision boundary). Not calibrated, not validated, and not a "
              "probability of harm: no paired video+text harm labels exist to fit or test the weights or cut-offs.")
FORMULA = "C = 0.70 x T + 0.30 x V;  s = 50*p/thr below threshold, 50 + 50*(p-thr)/(1-thr) at/above it"


def norm(p: float, thr: float) -> float:
    p, thr = float(p), float(thr)
    s = 50.0 * p / thr if p < thr else 50.0 + 50.0 * (p - thr) / (1.0 - thr)
    return max(0.0, min(100.0, s))


def _text_score(text_entry: Optional[Dict[str, Any]], t_block: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not t_block.get("available") or not text_entry:
        return None
    best = None
    for src in text_entry["result"]["sources"]:
        if src.get("status") != "analyzed":
            continue
        for seg in src["segments"]:
            r = seg["result"]
            where = {"source": src["source"], "start_s": seg.get("start_s"), "text": seg.get("text")}
            th = r["threat"]["probabilities"]
            q = max(th["implicit"], th["explicit"])
            cls = "implicit" if th["implicit"] >= th["explicit"] else "explicit"
            cands = [(norm(q, th["non"]) if th["non"] < 1 else 0.0, f"{cls} threat", q, f"P(non-threat) {th['non']:.3f}")]
            heads = dict(r["harm_heads"])
            heads["gender-targeted hate (derived)"] = r["gender_hate"]
            for name, h in heads.items():
                cands.append((norm(h["probability"], h["threshold"]), name, h["probability"], str(h["threshold"])))
            for s, name, p, thr in cands:
                if best is None or s > best["score"]:
                    best = dict(where, score=s, head=name, probability=round(float(p), 4), boundary=thr)
    if best is None:
        return None
    best["score"] = round(best["score"], 1)
    best["flagged"] = best["score"] >= 50.0
    return best


def compute_review_score(fusion: Dict[str, Any], text_entry: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    v = fusion["modalities"]["video"]
    V = None
    if v.get("available"):
        V = {"score": round(norm(v["anomaly_probability"], v["threshold"]), 1), "probability": v["anomaly_probability"],
             "threshold": v["threshold"], "label": v["label"], "flagged": bool(v["anomaly"])}
    T = _text_score(text_entry, fusion["modalities"]["text"])

    steps: List[str] = []
    missing = [m for m in fusion["missing"] if m["modality"] != "audio"]
    if V and T:
        C = W_TEXT * T["score"] + W_VIDEO * V["score"]
        weights = {"text": W_TEXT, "video": W_VIDEO}
        steps.append(f"Text risk T = {T['score']:.1f}/100 (strongest head: {T['head']}, P {T['probability']:.3f}, "
                     f"boundary {T['boundary']}).")
        steps.append(f"Video anomaly V = {V['score']:.1f}/100 (P(anomaly) {V['probability']:.3f}, threshold "
                     f"{V['threshold']}; visual anomaly evidence only).")
        steps.append(f"Combined = 0.70 x {T['score']:.1f} + 0.30 x {V['score']:.1f} = {0.7 * T['score']:.1f} + "
                     f"{0.3 * V['score']:.1f} = {C:.1f}.")
    elif T or V:
        only = T or V
        name = "text" if T else "video"
        C = only["score"]
        weights = {name: 1.0}
        other = "video" if T else "text"
        steps.append(f"Only the {name} modality produced output; the {other} modality is missing, so it is NOT "
                     f"scored as 0. Weights renormalised over available modalities: combined = {name} score "
                     f"= {C:.1f}.")
    else:
        C, weights = None, {}
        steps.append("No model produced an output, so no score is given.")

    if C is None:
        verdict = "NOT ANALYSED"
    else:
        verdict = "HIGH RISK" if C >= CUT_HIGH else "MODERATE RISK" if C >= CUT_MODERATE else "LOW RISK"
        steps.append(f"Verdict from the combined score: LOW < {CUT_MODERATE:.0f} <= MODERATE < {CUT_HIGH:.0f} <= HIGH "
                     f"-> {verdict}.")
    if missing:
        steps.append("Missing or unavailable: " + "; ".join(m["note"] for m in missing))
    pattern = {"HIGH_PRIORITY": "Both modalities crossed their thresholds (corroborated)",
               "TEXT_HARMFUL": "Text crossed its threshold; video normal or unavailable",
               "VISUAL_ANOMALY": "Video anomaly; no harmful language detected or no text available",
               "NO_DETECTED_SIGNALS": "Neither modality crossed its threshold (not a guarantee of safety)",
               "NOT_ANALYZED": "Nothing could be analysed"}[fusion["outcome"]]
    return {
        "label": LABEL, "version": "weighted_v2", "score": None if C is None else int(round(C)),
        "score_exact": None if C is None else round(C, 1), "out_of": 100, "verdict": verdict,
        "review_type": pattern, "fusion_outcome": fusion["outcome"],
        "weights": weights, "cutoffs": {"moderate": CUT_MODERATE, "high": CUT_HIGH},
        "components": {"text": T, "video": V},
        "contributions": None if not (V and T) else {"text": round(W_TEXT * T["score"], 1),
                                                     "video": round(W_VIDEO * V["score"], 1)},
        "steps": steps, "formula": FORMULA, "disclaimer": DISCLAIMER,
        "is_probability": False, "calibrated": False, "validated": False,
    }
