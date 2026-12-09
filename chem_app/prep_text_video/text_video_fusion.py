"""
PROVISIONAL text-video integration layer (2026-12-09). Not connected to anything.

Status of the rule implemented here
-----------------------------------
PROVISIONAL. It is a hand-written OR rule: it is NOT trained, NOT calibrated and NOT validated.
There are no labelled video+text examples in this project, so its accuracy cannot be measured.
It must not be presented as a model result.

Principles
----------
* Each model keeps its own output and its own threshold (the one that came with that model).
  Nothing is averaged, re-weighted or re-thresholded here.
* Video GAT is a UCF-Crime NORMAL vs ANOMALY detector. Its output is reported as a
  "video_anomaly" signal with labels ANOMALY / NORMAL. It is NOT translated into HARMFUL / SAFE.
* Text-model outputs are reported per head (threat class, each MHS head) and per text source
  (typed text, OCR subtitle strip, OCR full frame).
* The combined outcome is FLAG_FOR_REVIEW (at least one signal fired), NO_SIGNAL_FIRED
  (everything that ran stayed under its own threshold) or NOT_ANALYZED (nothing ran). These are
  deliberately not called HARMFUL / SAFE, because the signals mean different things.

Expected inputs
---------------
video_result : the dict returned by chem_app.inference.video_gat_inference.VideoGATModel.predict
               (only "harmful_probability" and "threshold" are read; despite the key name, that
               probability is P(anomaly)), or None if no video was analysed.
text_results : list of dicts, one per text source:
    {"source": "typed" | "ocr_subtitle" | "ocr_full_frame",
     "text": "...",
     "output": {                                  # PLACEHOLDER schema for the unified text model;
        "model_id": "...",                        # confirm against the final checkpoint before use
        "threat_probs": {"non": p, "implicit": p, "explicit": p},
        "mhs_probs": {"hate": p, "insult": p, "humiliate": p, "violence": p, "dehumanize": p},
        "mhs_thresholds": {"hate": t, ...}}}      # thresholds chosen on inner-dev by the trainer
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

RULE_STATUS = ("PROVISIONAL: hand-written OR rule. Not trained, not calibrated, not validated; "
               "no paired video+text labels exist to measure it.")
TEXT_SOURCES = ("typed", "ocr_subtitle", "ocr_full_frame")
THREAT_CLASSES = ("non", "implicit", "explicit")
MHS_HEADS = ("hate", "insult", "humiliate", "violence", "dehumanize")


class FusionInputError(ValueError):
    pass


def _prob(x: Any, what: str) -> float:
    try:
        p = float(x)
    except (TypeError, ValueError):
        raise FusionInputError(f"{what} is not a number: {x!r}")
    if math.isnan(p) or not 0.0 <= p <= 1.0:
        raise FusionInputError(f"{what} must be in [0, 1], got {p}")
    return p


def _video_signal(video_result: Dict[str, Any]) -> Dict[str, Any]:
    p = _prob(video_result.get("harmful_probability"), "Video GAT P(anomaly)")
    thr = _prob(video_result.get("threshold"), "Video GAT threshold")
    fired = p >= thr
    return {"signal": "video_anomaly", "model": "Video GAT (UCF-Crime normal vs anomaly)",
            "source": "video", "label": "ANOMALY" if fired else "NORMAL",
            "probability": round(p, 4), "threshold": thr,
            "threshold_origin": "Video GAT checkpoint (chosen on its validation split)",
            "fired": fired,
            "meaning": "visual anomaly / crime-like event in surveillance-style footage; "
                       "not a judgement about text or policy categories"}


def _text_signals(entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    src = entry.get("source")
    if src not in TEXT_SOURCES:
        raise FusionInputError(f"unknown text source {src!r}; expected one of {TEXT_SOURCES}")
    out = entry.get("output")
    if not isinstance(out, dict):
        raise FusionInputError(f"text source {src!r} has no model output")
    model = str(out.get("model_id") or "unified text model")
    sigs: List[Dict[str, Any]] = []

    tp = out.get("threat_probs")
    if tp is not None:
        probs = {c: _prob(tp.get(c), f"{src} threat P({c})") for c in THREAT_CLASSES}
        if abs(sum(probs.values()) - 1.0) > 1e-3:
            raise FusionInputError(f"{src} threat probabilities must sum to 1, got {sum(probs.values()):.4f}")
        top = max(THREAT_CLASSES, key=lambda c: probs[c])   # the trainer evaluates this head by argmax
        sigs.append({"signal": "text_threat", "model": model, "source": src, "label": top.upper(),
                     "probability": round(1.0 - probs["non"], 4), "class_probabilities":
                     {c: round(v, 4) for c, v in probs.items()}, "threshold": "argmax",
                     "threshold_origin": "argmax of the 3-class threat head (no tuned threshold)",
                     "fired": top != "non"})

    mp, mt = out.get("mhs_probs"), out.get("mhs_thresholds")
    if mp is not None:
        if not isinstance(mt, dict):
            raise FusionInputError(f"{src} has MHS probabilities but no per-head thresholds")
        for h in MHS_HEADS:
            if h not in mp:
                continue
            if h not in mt:
                raise FusionInputError(f"{src} MHS head {h!r} has no threshold")
            p, t = _prob(mp[h], f"{src} MHS {h}"), _prob(mt[h], f"{src} MHS {h} threshold")
            sigs.append({"signal": f"text_mhs_{h}", "model": model, "source": src,
                         "label": h.upper() if p >= t else f"NOT_{h.upper()}",
                         "probability": round(p, 4), "threshold": t,
                         "threshold_origin": "text model checkpoint (chosen on inner-dev split)",
                         "fired": p >= t})
    if not sigs:
        raise FusionInputError(f"text source {src!r} output has neither threat_probs nor mhs_probs")
    return sigs


def fuse(video_result: Optional[Dict[str, Any]] = None,
         text_results: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Combine separate model outputs with the provisional OR rule. Never averages scores."""
    signals: List[Dict[str, Any]] = []
    analysed: List[str] = []
    if video_result is not None:
        signals.append(_video_signal(video_result))
        analysed.append("video")
    for entry in text_results or []:
        signals.extend(_text_signals(entry))
        analysed.append(entry["source"])

    fired = [s for s in signals if s["fired"]]
    if not signals:
        outcome = "NOT_ANALYZED"
    elif fired:
        outcome = "FLAG_FOR_REVIEW"
    else:
        outcome = "NO_SIGNAL_FIRED"
    return {
        "outcome": outcome,
        "rule": "FLAG_FOR_REVIEW if any individual signal crosses its own model's threshold",
        "rule_status": RULE_STATUS,
        "sources_analysed": analysed,
        "fired_signals": [{"signal": s["signal"], "source": s["source"], "model": s["model"],
                           "label": s["label"], "probability": s["probability"],
                           "threshold": s["threshold"]} for s in fired],
        "signals": signals,
        "combined_score": None,  # intentionally absent: scores from different models are not comparable
    }
