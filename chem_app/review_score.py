"""
PROVISIONAL MULTIMODAL REVIEW SCORE (0-100). New file, 2026-12-10.

NOT a probability of harm, NOT calibrated, NOT validated: no paired video+text harm labels exist, so no
combined score can be calibrated. It is an explicit, explainable ranking aid for human review.

Rule:
  1. The band/verdict comes from the Fusion V2 decision table (each model judged by its OWN threshold):
       video ANOMALY and harmful text  -> HIGH RISK       (High-priority review)        score 70-100
       harmful text only               -> MODERATE RISK   (Text-based harmful content)  score 40-69
       video ANOMALY only              -> MODERATE RISK   (Visual anomaly review)       score 40-69
       neither                         -> LOW RISK        (No detected signals; not guaranteed safe) score 0-24
       nothing ran                     -> NOT ANALYSED    (no score)
     SAFE is never issued: audio is not analysed and Video GAT only knows surveillance-style anomalies.
  2. Each model's evidence strength is measured relative to its own threshold only:
       exceedance e = (p - thr) / (1 - thr)   for a signal at/above its threshold (0..1)
       closeness  c = p / thr                  for a signal below its threshold (0..1)
       text threat head (decided by argmax, no tuned threshold): e = (p_pred - 1/3) / (2/3);
       when the top class is "non": c = max(p_implicit, p_explicit) / p_non
  3. Position inside the band uses the strongest single value (never a sum or average of the two models):
       HIGH = 70 + 30*max(e_video, e_text);  MODERATE = 40 + 29*e_fired;  LOW = 24*max(c_video, c_text)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

LABEL = "PROVISIONAL MULTIMODAL REVIEW SCORE"
DISCLAIMER = ("Provisional review score for ranking cases for human review. It is not a probability of harm, "
              "not calibrated and not validated (no paired video+text harm labels exist). The verdict band comes "
              "from a fixed decision table; video and text scores are never added or averaged.")
FORMULA = ("Band from the decision table (each model vs its own threshold). Within the band: HIGH = 70 + 30*max(e), "
           "MODERATE = 40 + 29*e, LOW = 24*max(c); e = (p - thr)/(1 - thr), c = p/thr.")

BANDS = {
    "HIGH_PRIORITY": ("HIGH RISK", "High-priority review: corroborated by both modalities"),
    "TEXT_HARMFUL": ("MODERATE RISK", "Text-based harmful content"),
    "VISUAL_ANOMALY": ("MODERATE RISK", "Visual anomaly review"),
    "NO_DETECTED_SIGNALS": ("LOW RISK", "No detected signals (not guaranteed safe)"),
    "NOT_ANALYZED": ("NOT ANALYSED", "No model produced an output"),
}


def _clip(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _video_strength(v: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not v.get("available"):
        return None
    p, thr = v["anomaly_probability"], v["threshold"]
    if v["anomaly"]:
        return {"fired": True, "value": round(_clip((p - thr) / (1 - thr)), 4), "kind": "exceedance",
                "from": f"P(anomaly) {p:.3f} vs threshold {thr}"}
    return {"fired": False, "value": round(_clip(p / thr), 4), "kind": "closeness",
            "from": f"P(anomaly) {p:.3f} vs threshold {thr}"}


def _segment_signals(res: Dict[str, Any]) -> Tuple[List[Tuple[float, str]], List[Tuple[float, str]]]:
    """(exceedances, closenesses) for one text-model output, each as (value, description)."""
    exc, clo = [], []
    th = res["threat"]["probabilities"]
    top = res["threat"]["predicted"]
    if top != "non":
        exc.append((_clip((th[top] - 1 / 3) / (2 / 3)), f"{top} threat P {th[top]:.3f} (top class)"))
    else:
        other = max(th["implicit"], th["explicit"])
        clo.append((_clip(other / max(th["non"], 1e-6)), f"threat P {other:.3f} vs non-threat {th['non']:.3f}"))
    heads = dict(res["harm_heads"])
    heads["gender-targeted hate (derived)"] = res["gender_hate"]
    for name, h in heads.items():
        p, t = h["probability"], h["threshold"]
        if h["detected"]:
            exc.append((_clip((p - t) / (1 - t)), f"{name} P {p:.3f} vs threshold {t}"))
        else:
            clo.append((_clip(p / t), f"{name} P {p:.3f} vs threshold {t}"))
    return exc, clo


def _text_strength(text_entry: Optional[Dict[str, Any]], t_block: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not t_block.get("available") or not text_entry:
        return None
    exc, clo = [], []
    for src in text_entry["result"]["sources"]:
        if src.get("status") != "analyzed":
            continue
        for seg in src["segments"]:
            e, c = _segment_signals(seg["result"])
            where = src["source"] + ("" if seg.get("start_s") is None else f" @{seg['start_s']:.0f}s")
            exc += [(v, f"{d} ({where})") for v, d in e]
            clo += [(v, f"{d} ({where})") for v, d in c]
    if exc:
        v, d = max(exc)
        return {"fired": True, "value": round(v, 4), "kind": "exceedance", "from": d}
    v, d = max(clo) if clo else (0.0, "no signal")
    return {"fired": False, "value": round(v, 4), "kind": "closeness", "from": d}


def compute_review_score(fusion: Dict[str, Any], text_entry: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    outcome = fusion["outcome"]
    sv = _video_strength(fusion["modalities"]["video"])
    st = _text_strength(text_entry, fusion["modalities"]["text"])
    verdict, review = BANDS[outcome]
    steps: List[str] = []
    if outcome == "NOT_ANALYZED":
        score = None
        steps.append("No model produced an output, so no score is given.")
    elif outcome == "HIGH_PRIORITY":
        m = max(sv["value"], st["value"])
        score = 70 + 30 * m
        steps.append("Both modalities crossed their own thresholds -> HIGH RISK band (70-100).")
        steps.append(f"Position in band from the stronger exceedance: max(video {sv['value']:.2f}, text "
                     f"{st['value']:.2f}) = {m:.2f} -> 70 + 30 x {m:.2f}.")
    elif outcome in ("TEXT_HARMFUL", "VISUAL_ANOMALY"):
        fired = st if outcome == "TEXT_HARMFUL" else sv
        name = "text" if outcome == "TEXT_HARMFUL" else "video"
        score = 40 + 29 * fired["value"]
        other = sv if name == "text" else st
        steps.append(f"Only the {name} modality crossed its threshold -> MODERATE RISK band (40-69).")
        steps.append(f"Position in band from the {name} exceedance {fired['value']:.2f} ({fired['from']}) -> "
                     f"40 + 29 x {fired['value']:.2f}.")
        steps.append("The other modality " + ("was unavailable, so the case cannot be corroborated." if other is None
                                              else "stayed below its threshold; it does not raise or lower this band."))
    else:
        cs = [s["value"] for s in (sv, st) if s is not None]
        m = max(cs) if cs else 0.0
        score = 24 * m
        steps.append("No modality crossed its threshold -> LOW RISK band (0-24); not a guarantee of safety.")
        steps.append(f"Position in band from how close the nearest model came to its threshold ({m:.2f}) -> 24 x {m:.2f}.")
    missing = [m["modality"] for m in fusion["missing"] if m["modality"] != "audio"]
    if missing and outcome != "NOT_ANALYZED":
        steps.append("Missing modality: " + ", ".join(missing) + ". The score uses only the models that produced output.")
    return {
        "label": LABEL, "score": None if score is None else int(round(score)), "out_of": 100,
        "verdict": verdict, "review_type": review, "fusion_outcome": outcome,
        "band": {"HIGH RISK": [70, 100], "MODERATE RISK": [40, 69], "LOW RISK": [0, 24]}.get(verdict),
        "components": {"video": sv, "text": st}, "steps": steps,
        "formula": FORMULA, "disclaimer": DISCLAIMER, "is_probability": False, "calibrated": False,
    }
