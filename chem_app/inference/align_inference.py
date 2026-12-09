"""
Live inference for the original ALIGN text-image model.

Architecture: chem_eval.train_hateclipper_p3.HateClipperHead (fusion="align", proj_dim=1024),
3 seeds (42, 43, 44), ensemble = mean of the 3 sigmoid probabilities, threshold 0.15 (chosen on val).

Features are computed exactly as chem_eval/extract_features_clipL14_resumable.py does:
    model, preprocess = clip.load("ViT-L/14", device="cpu")
    text : clip.tokenize([text or ""], truncate=True) -> encode_text -> float -> L2 normalise
    image: preprocess(PIL.open(path).convert("RGB")) -> encode_image -> float -> L2 normalise

Checkpoints are only read (torch.load); nothing is written.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from typing import Any, Dict, List, Optional

from chem_app import config


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


class AlignModel:
    name = "ALIGN"
    full_name = "ALIGN (Hate-CLIPper align head, 3-seed ensemble, CLIP ViT-L/14)"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self._error: Optional[str] = None
        self._clip = None
        self._model = None
        self._preprocess = None
        self._heads: List[Any] = []
        self._load_seconds: Optional[float] = None

    # ------------------------------------------------------------------ status
    def files_status(self) -> Dict[str, Any]:
        files = {os.path.basename(p): os.path.isfile(p) for p in config.ALIGN_CHECKPOINTS}
        return {"checkpoints": files, "clip_l14_weights": os.path.isfile(config.CLIP_L14_WEIGHTS)}

    def status(self) -> Dict[str, Any]:
        fs = self.files_status()
        available = all(fs["checkpoints"].values()) and fs["clip_l14_weights"]
        return {
            "name": self.name, "full_name": self.full_name, "modalities": ["text", "image"],
            "available": available, "loaded": self._loaded, "load_error": self._error,
            "load_seconds": self._load_seconds, "files": fs,
            "threshold": config.ALIGN_THRESHOLD, "recorded_validation": config.ALIGN_VAL_METRICS,
            "outputs_categories": False,
        }

    # ------------------------------------------------------------------ loading
    def load(self) -> None:
        with self._lock:
            if self._loaded:
                return
            t0 = time.time()
            try:
                import clip
                import torch
                from chem_eval.train_hateclipper_p3 import HateClipperHead

                missing = [p for p in config.ALIGN_CHECKPOINTS if not os.path.isfile(p)]
                if missing:
                    raise FileNotFoundError(f"ALIGN checkpoint(s) missing: {missing}")
                heads = []
                for p in config.ALIGN_CHECKPOINTS:
                    ck = torch.load(p, map_location="cpu", weights_only=False)
                    cfg = ck["config"]
                    if cfg.get("variant") != "align" or int(cfg.get("proj_dim", -1)) != 1024:
                        raise ValueError(f"{os.path.basename(p)} is not an ALIGN (proj_dim 1024) head: {cfg}")
                    head = HateClipperHead("align", cfg["proj_dim"], cfg["pre_dim"], cfg["pre_layers"],
                                           cfg["drop_in"], cfg["drop_pre"])
                    head.load_state_dict(ck["model_state_dict"])  # strict: architecture must match exactly
                    head.eval()
                    heads.append({"seed": int(cfg["seed"]), "head": head, "file": os.path.basename(p),
                                  "sha256": _sha256(p)[:16]})
                model, preprocess = clip.load("ViT-L/14", device="cpu")
                model.eval()
                self._clip, self._model, self._preprocess, self._heads = clip, model, preprocess, heads
                self._loaded, self._error = True, None
                self._load_seconds = round(time.time() - t0, 1)
            except Exception as exc:  # reported through /api/models/status
                self._error = f"{type(exc).__name__}: {exc}"
                raise

    # ------------------------------------------------------------------ inference
    def predict(self, text: Optional[str], image_path: Optional[str]) -> Dict[str, Any]:
        """Run ALIGN. Requires an image; text may be empty (then flagged as out of the validated setting)."""
        import torch
        from PIL import Image

        if image_path is None:
            raise ValueError("ALIGN needs an image (it was trained on text + image pairs).")
        self.load()
        t0 = time.time()
        text = text or ""
        with torch.no_grad():
            tok = self._clip.tokenize([text], truncate=True)
            t = self._model.encode_text(tok).float()
            t = t / t.norm(dim=-1, keepdim=True)
            with Image.open(image_path) as im:
                pix = self._preprocess(im.convert("RGB")).unsqueeze(0)
            i = self._model.encode_image(pix).float()
            i = i / i.norm(dim=-1, keepdim=True)
            seed_probs = [float(torch.sigmoid(h["head"](t, i))[0]) for h in self._heads]

            # Sensitivity check (real model outputs, not a fusion): same image, caption removed.
            no_text_probs = None
            if text.strip():
                t0_ = self._model.encode_text(self._clip.tokenize([""], truncate=True)).float()
                t0_ = t0_ / t0_.norm(dim=-1, keepdim=True)
                no_text_probs = [float(torch.sigmoid(h["head"](t0_, i))[0]) for h in self._heads]
            cos = float((t * i).sum())

        prob = sum(seed_probs) / len(seed_probs)
        thr = config.ALIGN_THRESHOLD
        harmful = prob >= thr
        warnings = []
        if not text.strip():
            warnings.append("No text was given. ALIGN was trained and validated on memes with captions, so an "
                            "image-only score is outside the validated setting.")
        warnings.append("ALIGN probabilities are known to be over-confident; read the score relative to the "
                        "0.15 decision threshold, not as a calibrated likelihood.")
        no_text_prob = (sum(no_text_probs) / len(no_text_probs)) if no_text_probs else None
        return {
            "model": self.name,
            "model_full_name": self.full_name,
            "modalities_used": ["text", "image"] if text.strip() else ["image"],
            "prediction": "HARMFUL" if harmful else "SAFE",
            "harmful_probability": round(prob, 4),
            "threshold": thr,
            "decision_rule": f"HARMFUL if mean of 3 seed probabilities >= {thr} (threshold chosen on validation)",
            "confidence": round(prob if harmful else 1.0 - prob, 4),
            "seed_probabilities": {f"seed{h['seed']}": round(p, 4) for h, p in zip(self._heads, seed_probs)},
            "seed_agreement": sum((p >= thr) == harmful for p in seed_probs),
            "explanation": {
                "type": "model outputs and input sensitivity (no category head exists)",
                "clip_text_image_cosine": round(cos, 4),
                "probability_without_text": None if no_text_prob is None else round(no_text_prob, 4),
                "text_effect": None if no_text_prob is None else round(prob - no_text_prob, 4),
            },
            "categories": None,
            "recorded_validation": config.ALIGN_VAL_METRICS,
            "warnings": warnings,
            "inference_seconds": round(time.time() - t0, 2),
        }
