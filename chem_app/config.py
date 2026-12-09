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
