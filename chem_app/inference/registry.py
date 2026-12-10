"""Single shared instance of each model (lazy-loaded on first use) and the routing rules."""

from __future__ import annotations

from typing import Any, Dict

from chem_app.inference.align_inference import AlignModel
from chem_app.inference.text_model_inference import UnifiedTextModel
from chem_app.inference.video_gat_inference import VideoGATModel

ALIGN = AlignModel()
VIDEO_GAT = VideoGATModel()
TEXT_MODEL = UnifiedTextModel()  # existing unified text model v2 (added 2026-12-09)

AUDIO_STATUS: Dict[str, Any] = {
    "name": "Audio",
    "available": False,
    "loaded": False,
    "modalities": ["audio"],
    "reason": ("No trained CHEM audio model exists in this project. encoders/audio_encoder.py is a heuristic "
               "(Whisper transcript + text toxicity + acoustic statistics) with no trained classifier or "
               "checkpoint, so audio predictions are not offered."),
}

TEXT_ONLY_STATUS: Dict[str, Any] = {
    "name": "Text-only",
    "available": False,
    "reason": "No trained text-only model is connected. Text is analysed by ALIGN together with an image.",
}

FUTURE_SLOTS = {"qwen2_vl_2b": {"available": False, "reason": "On hold (not trained). Slot kept for later."}}


def models_status() -> Dict[str, Any]:
    from chem_app import config
    tm = TEXT_MODEL.status()
    text_only = dict(tm, name="Unified text model", reason="Text (typed or read from video by OCR) is analysed "
                     "by the unified text model.") if config.TEXT_ONLY_USES_TEXT_MODEL else TEXT_ONLY_STATUS
    return {
        "text_image": ALIGN.status(),
        "video": VIDEO_GAT.status(),
        "text_model": tm,
        "audio": AUDIO_STATUS,
        "text_only": text_only,
        "future": FUTURE_SLOTS,
        "fusion": {"available": config.VIDEO_TEXT_FUSION_ENABLED, "version": "fusion_v2", "trained": False,
                   "note": "Provisional decision-level fusion of Video GAT and the unified text model: a fixed "
                           "rule table, not trained or validated. Scores are never averaged across models."},
        "ocr": {"available": config.OCR_ENABLED, "engine": "Windows built-in OCR (Windows.Media.Ocr)"},
    }
