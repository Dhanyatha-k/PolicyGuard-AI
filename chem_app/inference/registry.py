"""Single shared instance of each model (lazy-loaded on first use) and the routing rules."""

from __future__ import annotations

from typing import Any, Dict

from chem_app.inference.align_inference import AlignModel
from chem_app.inference.video_gat_inference import VideoGATModel

ALIGN = AlignModel()
VIDEO_GAT = VideoGATModel()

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
    return {
        "text_image": ALIGN.status(),
        "video": VIDEO_GAT.status(),
        "audio": AUDIO_STATUS,
        "text_only": TEXT_ONLY_STATUS,
        "future": FUTURE_SLOTS,
        "fusion": {"available": False,
                   "note": "No trained cross-modal fusion model exists. Each modality's model is reported "
                           "separately; scores are never averaged across models."},
    }
