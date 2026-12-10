"""
Live inference for the EXISTING unified multi-task text model (v2, toxic-bert + roberta-base, 3 seeds).

Nothing is trained or changed here. Checkpoints (read-only):
  E:\\policy-guard-data\\chem_text_unified_v1\\checkpoints_v2\\unified_mlp_v2_toxic_bert+roberta_base_seed{42,43,44}.pt
Ensemble thresholds (chosen by the trainer on its inner-dev split, never on test):
  E:\\policy-guard-data\\chem_text_unified_v1\\predictions_v2\\unified_mlp_v2_toxic_bert+roberta_base_val.pt

Feature pipeline reproduced exactly from chem_text/extract_text_features_v1.py + train_unified_text_v2.py:
  text: curly quotes -> straight (same QUOTES map), whitespace collapsed; max 128 tokens
  toxic-bert (unitary/toxic-bert, local cache only): mean-pooled last hidden state (768) + its 6 classifier logits
  roberta-base (local cache only): mean-pooled last hidden state (768)
  concat [toxic_bert feats, toxic_bert logits, roberta feats] = 1542 -> (x - mu) / sd (per-seed meta) -> Unified MLP
Ensemble = mean of the 3 seeds' probabilities (exactly how the trainer built and validated its ensemble).

Heads:
  threat   : softmax non / implicit / explicit (ThreatCore). Decision = argmax (as evaluated by the trainer).
  harm     : sigmoid hate / insult / humiliate / violence / dehumanize (Measuring Hate Speech), own thresholds.
  targets  : sigmoid race / religion / origin / gender / sexuality / age / disability / politics. Context only
             ("who the text is about"); a target alone is not harm.
  gender-targeted hate: DERIVED, P(hate) x P(target gender), with its own trainer threshold. Not a trained label.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Dict, List, Optional

from chem_app import config

THREAT_KEYS = ["non", "implicit", "explicit"]
HARM_HEADS = ["hate", "insult", "humiliate", "violence", "dehumanize"]
TARGET_HEADS = ["race", "religion", "origin", "gender", "sexuality", "age", "disability", "politics"]
HF_NAMES = {"toxic_bert": "unitary/toxic-bert", "roberta_base": "roberta-base"}
QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2026": "..."})


def normalise(text: str) -> str:
    """Same normalisation as training: curly quotes -> straight, whitespace collapsed."""
    return " ".join(str(text).translate(QUOTES).split())


class UnifiedTextModel:
    name = "Unified text model"
    full_name = "Unified text model v2 (toxic-bert + roberta-base, 3-seed ensemble)"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._loaded = False
        self._error: Optional[str] = None
        self._tok: Dict[str, Any] = {}
        self._enc: Dict[str, Any] = {}
        self._clf = None
        self._seeds: List[Any] = []
        self._metas: List[Dict[str, Any]] = []
        self._thr: Dict[str, float] = {}
        self._load_seconds: Optional[float] = None

    # ------------------------------------------------------------------ status / load
    def _files(self) -> Dict[str, bool]:
        f = {os.path.basename(p): os.path.isfile(p) for p in config.TEXT_MODEL_CHECKPOINTS}
        f[os.path.basename(config.TEXT_MODEL_THRESHOLDS)] = os.path.isfile(config.TEXT_MODEL_THRESHOLDS)
        return f

    def status(self) -> Dict[str, Any]:
        files = self._files()
        return {
            "name": self.name, "full_name": self.full_name, "modalities": ["text"],
            "available": all(files.values()), "loaded": self._loaded, "load_error": self._error,
            "load_seconds": self._load_seconds, "files": files,
            "thresholds": self._thr or None,
            "heads": {"threat": THREAT_KEYS, "harm": HARM_HEADS, "targets": TARGET_HEADS,
                      "derived": ["gender_hate = P(hate) x P(target gender)"]},
            "outputs_categories": True,
        }

    def load(self) -> None:
        with self._lock:
            if self._loaded:
                return
            t0 = time.time()
            try:
                import torch
                from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
                from chem_text.train_unified_text_v2 import Unified

                for p in list(config.TEXT_MODEL_CHECKPOINTS) + [config.TEXT_MODEL_THRESHOLDS]:
                    if not os.path.isfile(p):
                        raise FileNotFoundError(f"Text model file missing: {p}")
                seeds, metas = [], []
                for p in config.TEXT_MODEL_CHECKPOINTS:
                    ck = torch.load(p, map_location="cpu", weights_only=False)
                    if ck["meta"].get("encoders") != ["toxic_bert", "roberta_base"] or ck["in_dim"] != 1542:
                        raise ValueError(f"Unexpected checkpoint layout in {p}")
                    m = Unified(ck["in_dim"])
                    m.load_state_dict(ck["state_dict"])  # strict
                    m.eval()
                    seeds.append(m)
                    metas.append(ck["meta"])
                pv = torch.load(config.TEXT_MODEL_THRESHOLDS, map_location="cpu", weights_only=False)
                thr = {k: float(v) for k, v in pv["ensemble_thresholds"].items()}

                tok_tb = AutoTokenizer.from_pretrained(HF_NAMES["toxic_bert"], local_files_only=True)
                clf = AutoModelForSequenceClassification.from_pretrained(HF_NAMES["toxic_bert"], local_files_only=True).eval()
                tok_rb = AutoTokenizer.from_pretrained(HF_NAMES["roberta_base"], local_files_only=True)
                enc_rb = AutoModel.from_pretrained(HF_NAMES["roberta_base"], local_files_only=True).eval()

                self._tok = {"toxic_bert": tok_tb, "roberta_base": tok_rb}
                self._enc = {"toxic_bert": clf.bert, "roberta_base": enc_rb}
                self._clf = clf
                self._seeds, self._metas, self._thr = seeds, metas, thr
                self._loaded, self._error = True, None
                self._load_seconds = round(time.time() - t0, 1)
            except Exception as exc:
                self._error = f"{type(exc).__name__}: {exc}"
                raise

    # ------------------------------------------------------------------ features / prediction
    def _features(self, texts: List[str]):
        import torch
        blocks = []
        for key in ("toxic_bert", "roberta_base"):
            tok, enc = self._tok[key], self._enc[key]
            feats, logits = [], []
            for s in range(0, len(texts), 32):
                b = tok(texts[s:s + 32], padding=True, truncation=True, max_length=128, return_tensors="pt")
                with torch.no_grad():
                    out = enc(**b)
                    h = out.last_hidden_state
                    m = b["attention_mask"].unsqueeze(-1).float()
                    feats.append((h * m).sum(1) / m.sum(1))
                    if key == "toxic_bert":
                        logits.append(self._clf.classifier(self._clf.dropout(out.pooler_output)))
            blocks.append(torch.cat(feats))
            if logits:
                blocks.append(torch.cat(logits))
        return torch.cat(blocks, 1).float()

    def predict_raw(self, texts: List[str], normalise_text: bool = True):
        """Ensemble probabilities as numpy arrays: p3 [N,3], pb [N,5], pt [N,8]."""
        p3, pb, _ps, pt = self._ensemble(texts, normalise_text)
        return p3, pb, pt

    def _ensemble(self, texts: List[str], normalise_text: bool = True):
        """Same forward pass as before; additionally returns the model's existing MHS severity-regression head
        (predicted hate_speech_score, de-standardised with each checkpoint's own score_mu/score_sd). 2026-12-10."""
        import numpy as np
        from chem_text.train_unified_text_v2 import predict

        self.load()
        texts = [normalise(t) if normalise_text else str(t) for t in texts]
        with self._infer_lock:
            X = self._features(texts)
            P3, PB, PS, PT = [], [], [], []
            for m, meta in zip(self._seeds, self._metas):
                p3, pb, ps, pt = predict(m, (X - meta["mu"]) / meta["sd"])
                P3.append(p3.numpy()); PB.append(pb.numpy()); PT.append(pt.numpy())
                PS.append(ps.numpy() * float(meta["score_sd"]) + float(meta["score_mu"]))
        return np.mean(P3, 0), np.mean(PB, 0), np.mean(PS, 0), np.mean(PT, 0)

    def predict(self, texts: List[str]) -> List[Dict[str, Any]]:
        """One structured result per text. Thresholds are the trainer's; nothing is re-tuned here."""
        if not texts:
            return []
        t0 = time.time()
        p3, pb, ps, pt = self._ensemble(texts)
        th = self._thr
        out = []
        for i, text in enumerate(texts):
            threat = {k: round(float(p3[i, j]), 4) for j, k in enumerate(THREAT_KEYS)}
            top = max(THREAT_KEYS, key=lambda k: threat[k])
            harm = {h: {"probability": round(float(pb[i, j]), 4), "threshold": th[h],
                        "detected": bool(pb[i, j] >= th[h])} for j, h in enumerate(HARM_HEADS)}
            targets = {t: {"probability": round(float(pt[i, j]), 4), "threshold": th[f"tgt_{t}"],
                           "detected": bool(pt[i, j] >= th[f"tgt_{t}"])} for j, t in enumerate(TARGET_HEADS)}
            g = float(pb[i, 0] * pt[i, TARGET_HEADS.index("gender")])
            gender_hate = {"probability": round(g, 4), "threshold": th["gender_hate"],
                           "detected": bool(g >= th["gender_hate"]), "derived": "P(hate) x P(target gender)"}
            categories = []
            if top != "non":
                categories.append({"category": f"{top} threat", "probability": threat[top], "rule": "argmax of threat head"})
            for h in HARM_HEADS:
                if harm[h]["detected"]:
                    categories.append({"category": h, "probability": harm[h]["probability"], "threshold": harm[h]["threshold"]})
            if gender_hate["detected"]:
                categories.append({"category": "gender-targeted hate (derived)", "probability": gender_hate["probability"],
                                   "threshold": gender_hate["threshold"]})
            out.append({
                "text": text, "text_used": normalise(text),
                "prediction": "HARMFUL_LANGUAGE" if categories else "NO_HARMFUL_LANGUAGE",
                "categories": categories,
                "threat": {"probabilities": threat, "predicted": top},
                "harm_heads": harm, "targets": targets, "gender_hate": gender_hate,
                "targets_detected": [t for t in TARGET_HEADS if targets[t]["detected"]],
                # existing severity-regression head (MHS IRT hate_speech_score); not a probability, not a decision
                "severity_irt_pred": round(float(ps[i]), 4),
            })
        secs = round(time.time() - t0, 2)
        for o in out:
            o["inference_seconds_batch"] = secs
        return out
