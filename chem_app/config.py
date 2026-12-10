"""Paths and constants for the CHEM web app. Every model file here is opened read-only."""

from __future__ import annotations

import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR = os.path.join(REPO_ROOT, "model", "checkpoints")

# --- Text + image: original ALIGN (Hate-CLIPper align head, 3-seed ensemble on CLIP ViT-L/14) ---
ALIGN_CHECKPOINTS = [os.path.join(CKPT_DIR, f"p3_hateclipper_align_seed{s}.pt") for s in (42, 43, 44)]
ALIGN_THRESHOLD = 0.15  # chosen on val (protocol v1), CHEM_results_log.md row P3_hateclipper_align_ENSEMBLE3
ALIGN_VAL_METRICS = {"split": "val (614 memes, protocol v1)", "accuracy": 0.741, "f1": 0.658, "auroc": 0.799,
                     "threshold": ALIGN_THRESHOLD}
CLIP_L14_WEIGHTS = os.path.join(os.path.expanduser("~"), ".cache", "clip", "ViT-L-14.pt")

# --- Video: baseline Video GAT (pre-v7 GAT architecture, UCF-Crime normal vs anomaly) ---
VIDEO_GAT_CHECKPOINT = os.path.join(CKPT_DIR, "baseline_video_gat.pt")
VIDEO_RESULTS_JSON = os.path.join(CKPT_DIR, "video_baseline_results.json")
VIDEO_NUM_FRAMES = 16  # model/video_train.py NUM_FRAMES
VIDEO_OUTPUT_FPS = 8   # model/video_train.py OUTPUT_FPS (temporary MJPG clip, as in training)

# --- Text: EXISTING unified multi-task text model v2 (toxic-bert + roberta-base, 3 seeds). Read-only. ---
TEXT_MODEL_DIR = r"E:\policy-guard-data\chem_text_unified_v1"
TEXT_MODEL_CHECKPOINTS = [os.path.join(TEXT_MODEL_DIR, "checkpoints_v2",
                                       f"unified_mlp_v2_toxic_bert+roberta_base_seed{s}.pt") for s in (42, 43, 44)]
# ensemble thresholds chosen by the trainer on its inner-dev split (stored with its val predictions)
TEXT_MODEL_THRESHOLDS = os.path.join(TEXT_MODEL_DIR, "predictions_v2", "unified_mlp_v2_toxic_bert+roberta_base_val.pt")

# --- Video + text integration (added 2026-12-09, user-approved) ---
VIDEO_TEXT_FUSION_ENABLED = True       # False -> video analysis behaves exactly as before (Video GAT only)
OCR_ENABLED = True                     # conditional OCR with the Windows built-in engine (no install)
OCR_SAMPLE_FPS = 1.0                   # frames per second read for OCR
OCR_MAX_FRAMES = 120                   # cap so long videos stay fast on CPU
OCR_MIN_CHARS = 4                      # a line needs at least this many letters/digits to count as text
OCR_LOWERCASE = True                   # lowercase OCR text only (typed text is left as typed)
TEXT_ONLY_USES_TEXT_MODEL = True       # text without image/video -> unified text model (was: not analysed)

# --- System decision rules (chem_app/decision.py) ---
# The capitalization "text policy rule" is ON HOLD (user, 2026-12-09). When False, the rule is skipped: ALIGN's
# own prediction decides text + image, and text alone is not analysed. The code is kept so it can be re-enabled.
TEXT_POLICY_RULE_ENABLED = False

# --- Upload limits ---
MAX_TEXT_CHARS = 2000
MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_VIDEO_BYTES = 300 * 1024 * 1024
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv"}
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}

FRONTEND_DIR = os.path.join(REPO_ROOT, "chem_app", "frontend")
