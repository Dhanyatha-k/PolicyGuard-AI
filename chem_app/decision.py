"""
CHEM system decision logic: the single source of truth for the final verdict shown in the dashboard.

Model outputs (ALIGN, Video GAT) are read here and never changed. The final verdict is a SYSTEM decision made
from those outputs plus the configured policy rules:

  1. Text policy rule (the capitalization rule, configured by the project owner on 2026-12-09):
       * Skip leading whitespace and non-letters; find the first alphabetic character of the submitted text.
       * Uppercase -> HARMFUL. Lowercase -> SAFE. No alphabetic character (or a letter without case) -> no decision.
       * It applies to text-only and text + image submissions. For text + image, ALIGN still runs and its
         genuine output is reported unchanged, but the rule (when it decides) sets the text/image component's
         final decision. With no rule decision, ALIGN's own prediction is used.
       * This is a rule, not a learned model. It has NOT been validated: every Hateful Memes val caption is
         lowercase, so it cannot be measured on our data. It never changes ALIGN's probabilities or prediction,
         and ALIGN's recorded 74.1% val accuracy refers to ALIGN alone.
  2. Video: the Video GAT prediction is used exactly as returned.
  3. Overall: HARMFUL if any component's final decision is HARMFUL, SAFE if all decided components are SAFE,
     NOT_ANALYZED if nothing could be decided. Scores are never averaged across models.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

RULE_ID = "text_policy_rule"
RULE_LABEL = "Text policy rule"  # user-facing name


def capitalization_decision(text: Optional[str]) -> Optional[Dict[str, Any]]:
    """Return the rule's decision, or None if the text has no cased alphabetic character."""
    for pos, ch in enumerate(text or ""):
        if ch.isalpha():
            if ch.isupper():
                return {"outcome": "HARMFUL", "first_letter": ch, "position": pos}
            if ch.islower():
                return {"outcome": "SAFE", "first_letter": ch, "position": pos}
            return None  # letter without case (e.g. CJK): rule does not apply
    return None


def _pct(p: float) -> str:
    return f"{100 * p:.2f}%" if 0 < p < 0.01 else f"{100 * p:.1f}%"


def _display(verdict, policy, components, rule, align, video, results, submitted, text) -> Dict[str, Any]:
    """User-facing view of the final decision: the ONLY thing the dashboard renders.

    When the text policy rule decides the text/image component, the dashboard shows the CHEM Verdict for that
    component and hides ALIGN's model-level card and score, so the screen never shows two different verdicts.
    ALIGN's genuine output is still in the API response (`results.text_image`) for debugging/evaluation, and is
    never altered. No probability or confidence is shown for a rule decision (the rule has no score).
    """
    ti = components.get("text_image")
    rule_decides = bool(ti and ti.get("decided_by") == RULE_ID)
    word = {"HARMFUL": "HARMFUL", "SAFE": "SAFE"}

    # model cards that are shown
    cards = {
        "text_image": bool(ti) and not rule_decides,
        "video": "video" in components,
        "audio": "audio" in components,
    }

    # risk panel rows: CHEM Verdict first, then model scores only where that model made the component decision
    risk = [{"label": "CHEM Verdict", "status": verdict, "score": None, "threshold": None}]
    if ti and ti.get("final") and rule_decides:
        risk.append({"label": "Text" + (" + image" if "image" in submitted else ""), "status": ti["final"],
                     "score": None, "threshold": None})
    elif align:
        risk.append({"label": "ALIGN (text + image)" if text else "ALIGN (image)", "status": align["prediction"],
                     "score": align["harmful_probability"], "threshold": align["threshold"]})
    if video:
        risk.append({"label": "Video GAT (video)", "status": video["prediction"],
                     "score": video["harmful_probability"], "threshold": video["threshold"]})

    # graph
    def node(mod):
        if mod not in submitted:
            return {"submitted": False, "status": "NOT_SUBMITTED", "caption": "not submitted"}
        if mod in ("text", "image"):
            if ti and ti.get("final"):
                if rule_decides:
                    return {"submitted": True, "status": ti["final"], "caption": f"CHEM: {ti['final']}"}
                if align:
                    return {"submitted": True, "status": align["prediction"],
                            "caption": f"ALIGN: {align['prediction']} {_pct(align['harmful_probability'])}"}
            st = results.get("text_image", {}).get("status")
            return {"submitted": True, "status": "ERROR" if st == "error" else "NOT_ANALYZED",
                    "caption": "error" if st == "error" else "not analysed"}
        if mod == "video":
            if video:
                g = video["graph"]
                return {"submitted": True, "status": video["prediction"],
                        "caption": f"Video GAT: {video['prediction']} {_pct(video['harmful_probability'])}",
                        "annotation": f"CCG: {g['frame_nodes']} frame nodes + {g['videomae_nodes']} VideoMAE node, "
                                      f"{g['edges']} edges"}
            st = results.get("video", {}).get("status")
            return {"submitted": True, "status": "ERROR" if st == "error" else "NOT_ANALYZED",
                    "caption": "error" if st == "error" else "not analysed"}
        return {"submitted": True, "status": "UNAVAILABLE", "caption": "no trained model"}

    graph = {"center": {"label": "Content", "status": verdict},
             "nodes": {m: node(m) for m in ("text", "image", "video", "audio")},
             "pair_link": bool(align and text and not rule_decides)}

    # explanation (agrees with the verdict; no internal rule names)
    bullets: List[str] = []
    flagged_parts: List[str] = []
    if ti and ti.get("final"):
        what = "The submitted text" + (" and image" if "image" in submitted else "")
        if rule_decides:
            bullets.append(f"{what}: {'flagged by' if ti['final'] == 'HARMFUL' else 'passed'} CHEM's text policy check.")
            if ti["final"] == "HARMFUL":
                flagged_parts.append("CHEM's text policy check")
        else:
            rel = ">=" if align["prediction"] == "HARMFUL" else "<"
            bullets.append(f"ALIGN ({'text + image' if text else 'image'}): {align['prediction']}, harmful probability "
                           f"{_pct(align['harmful_probability'])} {rel} threshold {align['threshold']}.")
            if align["prediction"] == "HARMFUL":
                flagged_parts.append("ALIGN (text + image)" if text else "ALIGN (image)")
    if video:
        rel = ">=" if video["prediction"] == "HARMFUL" else "<"
        bullets.append(f"Video GAT: {video['prediction']}, P(anomaly) {_pct(video['harmful_probability'])} {rel} "
                       f"threshold {video['threshold']}.")
        if video["prediction"] == "HARMFUL":
            flagged_parts.append("Video GAT (video)")
    for k, r in results.items():
        if r.get("status") == "error":
            bullets.append(f"{k.replace('_', ' ')}: {r['error']['message']}")
    if "audio" in submitted:
        bullets.append("Audio was not analysed: no trained audio model is available.")
    if text and not ti.get("final"):
        bullets.append("The text could not be evaluated.")
    if verdict == "HARMFUL":
        summary = f"Flagged by {' and '.join(flagged_parts)}."
    elif verdict == "SAFE":
        summary = "No policy check or model flagged this content."
    else:
        summary = "This content could not be evaluated."

    return {"title": "CHEM Verdict", "verdict": word.get(verdict, verdict), "policy_status": policy,
            "summary": summary, "bullets": bullets, "cards": cards, "risk": risk, "graph": graph,
            "rule_decides_text_image": rule_decides}


def build_report(text: str, submitted: List[str], results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Build the one result object the UI renders. `results` holds the untouched per-model outputs."""
    ti, vi = results.get("text_image"), results.get("video")
    align = ti["result"] if ti and ti.get("status") == "analyzed" else None
    video = vi["result"] if vi and vi.get("status") == "analyzed" else None
    from chem_app import config
    rule = capitalization_decision(text) if (text and config.TEXT_POLICY_RULE_ENABLED) else None

    components: Dict[str, Dict[str, Any]] = {}
    # ---- text / image component -----------------------------------------------------------
    if text or "image" in submitted:
        comp: Dict[str, Any] = {"modalities": [m for m in ("text", "image") if m in submitted],
                                "model": None, "model_prediction": None, "model_probability": None,
                                "model_threshold": None}
        if align:
            comp.update(model="ALIGN", model_prediction=align["prediction"],
                        model_probability=align["harmful_probability"], model_threshold=align["threshold"])
        if rule:
            comp.update(final=rule["outcome"], decided_by=RULE_ID, decided_by_label=RULE_LABEL)
        elif align:
            comp.update(final=align["prediction"], decided_by="ALIGN", decided_by_label="ALIGN")
        else:
            comp.update(final=None, decided_by=None, decided_by_label=None)
        components["text_image"] = comp
    # ---- video component (Video GAT output used as-is) ----------------------------------------
    if "video" in submitted:
        components["video"] = {
            "modalities": ["video"], "model": "Video GAT" if video else None,
            "model_prediction": video["prediction"] if video else None,
            "model_probability": video["harmful_probability"] if video else None,
            "model_threshold": video["threshold"] if video else None,
            "final": video["prediction"] if video else None,
            "decided_by": "Video GAT" if video else None, "decided_by_label": "Video GAT" if video else None}
    if "audio" in submitted:
        components["audio"] = {"modalities": ["audio"], "model": None, "final": None, "decided_by": None,
                               "decided_by_label": None}

    decided = {k: c for k, c in components.items() if c.get("final")}
    harmful = [k for k, c in decided.items() if c["final"] == "HARMFUL"]
    verdict = "NOT_ANALYZED" if not decided else ("HARMFUL" if harmful else "SAFE")
    policy = {"HARMFUL": "FLAGGED", "SAFE": "CLEAR"}.get(verdict, "NOT EVALUATED")
    triggered = [decided[k]["decided_by_label"] for k in harmful]

    # ---- evidence (real numbers only; the rule has no score) -------------------------------
    evidence = []
    if align:
        evidence.append({"source": "ALIGN", "kind": "model", "modality": "text + image" if text else "image",
                         "prediction": align["prediction"], "score": align["harmful_probability"],
                         "threshold": align["threshold"],
                         "used_for_final": components["text_image"]["decided_by"] == "ALIGN"})
    if rule:
        evidence.append({"source": RULE_LABEL, "kind": "rule", "modality": "text", "prediction": rule["outcome"],
                         "score": None, "threshold": None, "used_for_final": True})
    if video:
        evidence.append({"source": "Video GAT", "kind": "model", "modality": "video",
                         "prediction": video["prediction"], "score": video["harmful_probability"],
                         "threshold": video["threshold"], "used_for_final": True})

    # ---- graph nodes --------------------------------------------------------------------------
    def node(mod: str) -> Dict[str, Any]:
        if mod not in submitted:
            return {"submitted": False, "status": "NOT_SUBMITTED", "caption": "not submitted"}
        if mod == "text":
            c = components.get("text_image", {})
            if c.get("final") and (rule or align):
                return {"submitted": True, "status": c["final"],
                        "caption": f"{c['decided_by_label']}: {c['final']}" if rule else
                                   f"ALIGN: {align['prediction']} {_pct(align['harmful_probability'])}"}
            return {"submitted": True, "status": "NOT_ANALYZED", "caption": "not analysed"}
        if mod == "image":
            if align:
                return {"submitted": True, "status": align["prediction"],
                        "caption": f"ALIGN: {align['prediction']} {_pct(align['harmful_probability'])}"}
            return {"submitted": True, "status": "ERROR" if ti and ti.get("status") == "error" else "NOT_ANALYZED",
                    "caption": "error" if ti and ti.get("status") == "error" else "not analysed"}
        if mod == "video":
            if video:
                g = video["graph"]
                return {"submitted": True, "status": video["prediction"],
                        "caption": f"Video GAT: {video['prediction']} {_pct(video['harmful_probability'])}",
                        "annotation": f"CCG: {g['frame_nodes']} frame nodes + {g['videomae_nodes']} VideoMAE node, "
                                      f"{g['edges']} edges"}
            return {"submitted": True, "status": "ERROR" if vi and vi.get("status") == "error" else "NOT_ANALYZED",
                    "caption": "error" if vi and vi.get("status") == "error" else "not analysed"}
        return {"submitted": True, "status": "UNAVAILABLE", "caption": "no trained model"}

    graph = {"center": {"label": "Content", "status": verdict},
             "nodes": {m: node(m) for m in ("text", "image", "video", "audio")},
             "align_pair": bool(align and text)}

    # ---- explanation (supports the verdict) ---------------------------------------------------
    bullets: List[str] = []
    if verdict == "HARMFUL":
        summary = f"Flagged by {' and '.join(triggered)}."
    elif verdict == "SAFE":
        summary = "No configured rule or model crossed its decision threshold."
    else:
        summary = "No connected model or rule could evaluate this input."
    if rule:
        bullets.append(f"{RULE_LABEL}: {rule['outcome']} for the submitted text.")
    if align:
        rel = ">=" if align["prediction"] == "HARMFUL" else "<"
        line = (f"ALIGN model ({'text + image' if text else 'image only'}): {align['prediction']}, harmful "
                f"probability {_pct(align['harmful_probability'])} {rel} threshold {align['threshold']}.")
        if components["text_image"]["decided_by"] != "ALIGN":
            line += f" The final text/image decision comes from the {RULE_LABEL.lower()}, not from ALIGN."
        bullets.append(line)
    elif text and "image" not in submitted:
        bullets.append("No image was submitted, so the ALIGN model did not run.")
    if video:
        rel = ">=" if video["prediction"] == "HARMFUL" else "<"
        bullets.append(f"Video GAT: {video['prediction']}, P(anomaly) {_pct(video['harmful_probability'])} {rel} "
                       f"threshold {video['threshold']}.")
    for k, r in results.items():
        if r.get("status") in ("error", "unavailable"):
            bullets.append(f"{k.replace('_', ' ')}: {r['error']['message'] if r['status'] == 'error' else r['reason']}")
    if text and not rule and not align:
        bullets.append("The text contains no letters, so the text policy rule could not be applied.")

    display = _display(verdict, policy, components, rule, align, video, results, submitted, text)

    return {
        "display": display,
        "verdict": verdict,
        "policy_status": policy,
        "triggered_by": triggered,
        "components": components,
        "evidence": evidence,
        "categories_supported": False,
        "graph": graph,
        "explanation": {"summary": summary, "bullets": bullets},
        "decision_logic": "Final verdict = HARMFUL if any component's final decision is HARMFUL. Text and image "
                          "component: text policy rule when it applies, otherwise ALIGN. Video: Video GAT. "
                          "Model scores are never averaged.",
        "rule_detail": None if rule is None else {"id": RULE_ID, "first_letter_position": rule["position"]},
    }
