"""
PROVISIONAL HEURISTIC COMBINED RISK SCORE, "dominant + boost" with sub-threshold cap.
Approved by the user on 2026-12-10. New file; replaces review_score_v2 (option A) in the app.

Not calibrated, not validated, not a probability of harm: no paired video+text harm labels exist.

1. Individual scores, each against its OWN model threshold (50 = that model's decision line):
       p <  thr : s = 50 * p / thr
       p >= thr : s = 50 + 50 * (p - thr) / (1 - thr)
   Video GAT score V = s(P(anomaly), 0.23).  Visual-anomaly evidence only, never hate/threat.
   Text harm score T = max over text segments and heads of s(head, head threshold); threat head (argmax):
       q = max(P implicit, P explicit) against boundary P(non-threat).
2. M = max(T, V), m = min(T, V)
       C = M + 0.3 * m * (100 - M) / 100
       if M < 50: C = min(C, 49.9)   (two sub-threshold scores cannot combine into HARMFUL)
   One modality missing / failed / no text: C = the available score (no zero-fill, no boost); disclosed.
3. Verdict: HARMFUL if C >= 50, else SAFE.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from chem_app.review_score_v2 import _text_score, norm

BOOST = 0.3
CUTOFF = 50.0
CAP_BELOW = 49.9
LABEL = "PROVISIONAL HEURISTIC COMBINED RISK SCORE"
DISCLAIMER = ("Provisional, heuristic score (dominant + boost). Each model is scored against its own threshold "
              "(50 = its decision line); the stronger signal leads and the weaker adds a smaller boost. Not "
              "calibrated, not validated and not a probability of harm: no paired video+text harm labels exist.")
FORMULA = "C = M + 0.3 x m x (100 - M) / 100, M = max(T, V), m = min(T, V); if M < 50, C <= 49.9; HARMFUL if C >= 50"
VIDEO_NOTE = ("Video GAT detects visual anomalies (unusual, crime-like footage in surveillance-style video). "
              "A video-driven HARMFUL means the footage needs human review; it is not proof of hate speech or threats.")


def _fmt_t(t):
    return "" if t is None else f" at {int(t // 60)}:{int(t % 60):02d}"


def compute_review_score(fusion: Dict[str, Any], text_entry: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    v = fusion["modalities"]["video"]
    V = None
    if v.get("available"):
        V = {"score": round(norm(v["anomaly_probability"], v["threshold"]), 1), "probability": v["anomaly_probability"],
             "threshold": v["threshold"], "label": v["label"], "flagged": bool(v["anomaly"])}
    T = _text_score(text_entry, fusion["modalities"]["text"])
    missing = [m for m in fusion["missing"] if m["modality"] != "audio"]
    steps: List[str] = []

    if T:
        steps.append(f"Text harm score T = {T['score']:.1f}/100 (strongest: {T['head']}, P {T['probability']:.3f}, "
                     f"own boundary {T['boundary']}{_fmt_t(T.get('start_s'))}).")
    if V:
        steps.append(f"Video GAT score V = {V['score']:.1f}/100 (P(anomaly) {V['probability']:.3f}, threshold "
                     f"{V['threshold']}; visual anomaly evidence, not hate/threat).")

    driver = None
    boost = 0.0
    capped = False
    if T and V:
        M, m = (T["score"], V["score"]) if T["score"] >= V["score"] else (V["score"], T["score"])
        driver = "text" if T["score"] >= V["score"] else "video"
        boost = BOOST * m * (100 - M) / 100
        C = M + boost
        steps.append(f"Dominant M = {M:.1f} ({driver}), other m = {m:.1f}. C = {M:.1f} + 0.3 x {m:.1f} x "
                     f"(100 - {M:.1f}) / 100 = {M:.1f} + {boost:.1f} = {C:.1f}.")
    elif T or V:
        only = T or V
        driver = "text" if T else "video"
        M = C = only["score"]
        steps.append(f"Only the {driver} modality produced output; the other is missing and is NOT scored as 0. "
                     f"C = {driver} score = {C:.1f} (no boost).")
    else:
        M = C = None
        steps.append("No model produced an output, so no score or verdict is given.")

    if C is not None and M < CUTOFF and C > CAP_BELOW:
        steps.append(f"Both scores are below 50 (M = {M:.1f}), so C is capped at {CAP_BELOW}: two sub-threshold "
                     f"signals cannot combine into HARMFUL.")
        C, capped = CAP_BELOW, True

    if C is None:
        verdict, headline = "NOT ANALYSED", "No model produced an output."
    elif C >= CUTOFF:
        verdict = "HARMFUL"
        both = bool(T and V and T["score"] >= CUTOFF and V["score"] >= CUTOFF)
        if both:
            headline = (f"HARMFUL — corroborated: harmful language ({T['head']}{_fmt_t(T.get('start_s'))}) and a "
                        "visual anomaly. The anomaly is review evidence, not proof of hate or threats.")
        elif driver == "text" or (T and T["score"] >= CUTOFF):
            headline = f"HARMFUL — driven by harmful language: {T['head']}{_fmt_t(T.get('start_s'))}."
        else:
            headline = ("HARMFUL — driven by a visual anomaly (Video GAT): unusual, crime-like footage that needs "
                        "human review. Not proof of hate speech or threats.")
    else:
        verdict = "SAFE"
        headline = "SAFE — no model crossed its threshold. Not a guarantee: audio is not analysed."
    if C is not None:
        steps.append(f"Verdict: HARMFUL if C >= 50, otherwise SAFE -> {verdict} ({C:.1f}).")

    # short plain-language explanation (UI spec, 2026-12-10)
    t_hit, v_hit = bool(T and T["score"] >= CUTOFF), bool(V and V["score"] >= CUTOFF)
    if T and V:
        if t_hit and v_hit:
            explanation = "Both modalities detected concerning signals."
        elif v_hit:
            explanation = "Video signal is dominant; text signal provides a smaller boost."
        elif t_hit:
            explanation = "Text signal is dominant; video signal provides a smaller boost."
        else:
            explanation = "Neither modality crossed its decision threshold."
    elif T or V:
        name = "text model" if T else "Video GAT"
        other = "Video GAT" if T else "text model"
        explanation = (f"Only the {name} was available, so the score uses only the {name} score "
                       f"({other} missing, not counted as 0). "
                       + ("It crossed its decision threshold." if (t_hit or v_hit) else "It did not cross its decision threshold."))
    else:
        explanation = "No model produced an output."
    if V and T is None:
        calc_mode = "video_only"
    elif T and V is None:
        calc_mode = "text_only"
    elif T and V:
        calc_mode = "both"
    else:
        calc_mode = "none"
    calc = None if C is None else {
        "mode": calc_mode, "M": round(M, 1), "m": None if calc_mode != "both" else round(min(T["score"], V["score"]), 1),
        "boost": round(boost, 1), "uncapped": round(M + boost, 1), "capped": capped, "C": round(C, 1)}
    if missing:
        steps.append("Missing or unavailable: " + "; ".join(m["note"] for m in missing))

    return {
        "label": LABEL, "version": "dominant_boost_v3", "score": None if C is None else round(C, 1),
        "score_exact": None if C is None else round(C, 2), "out_of": 100, "verdict": verdict,
        "review_type": headline, "fusion_outcome": fusion["outcome"], "driver": driver,
        "dominant": None if M is None else round(M, 1), "boost": round(boost, 2), "capped": capped,
        "cutoff": CUTOFF, "components": {"text": T, "video": V},
        "explanation": explanation, "calc": calc, "display_label": "Provisional Multimodal Risk Score",
        "video_note": VIDEO_NOTE if V else None,
        "steps": steps, "formula": FORMULA, "disclaimer": DISCLAIMER,
        "is_probability": False, "calibrated": False, "validated": False,
    }
