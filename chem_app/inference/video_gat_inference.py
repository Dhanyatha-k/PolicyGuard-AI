"""
Live inference for the baseline Video GAT (model/checkpoints/baseline_video_gat.pt).

Checked facts (2026-12-09):
  * baseline_video_gat.pt is byte-identical to best_video_gat.pt (same SHA-256), the checkpoint
    model/video_train.py wrote (epoch 4, val F1 0.849, val AUROC 0.904, threshold 0.23 chosen on val).
  * Its weights match model/gat_model_pre_v7.CHEMGraphAttentionNetwork (gat1 768->256x8, gat2 2048->2,
    Linear(2,2)), NOT the current v7 model/gat_model.py. Loading is strict.
  * Trained on UCF-Crime frame sequences: label 0 = NormalVideos, 1 = any crime/anomaly category.

Pipeline reused from model/video_train.py:
  sample 16 frames evenly (np.linspace) -> write a temporary 8 fps MJPG .avi (_make_temporary_video)
  -> encoders.video_encoder.VideoEncoder.encode(path, num_frames=16)   (CLIP ViT-B/32 frame nodes + VideoMAE node)
  -> graph.graph_builder.build_graph(elements)  -> GAT -> exp(log_softmax)[:, 1]
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from typing import Any, Dict, Optional

from chem_app import config


class VideoGATModel:
    name = "Video GAT"
    full_name = "Video GAT (baseline, UCF-Crime normal vs anomaly)"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._loaded = False
        self._error: Optional[str] = None
        self._encoder = None
        self._model = None
        self._threshold: Optional[float] = None
        self._ckpt_meta: Dict[str, Any] = {}
        self._load_seconds: Optional[float] = None

    def _recorded(self) -> Optional[Dict[str, Any]]:
        try:
            with open(config.VIDEO_RESULTS_JSON, encoding="utf-8") as f:
                r = json.load(f)
            return {"dataset": r.get("dataset"), "threshold": r.get("threshold"),
                    "validation": {k: round(v, 4) for k, v in r["validation"].items()},
                    "test": {k: round(v, 4) for k, v in r["test"].items() if k != "loss"}}
        except Exception:
            return None

    def status(self) -> Dict[str, Any]:
        exists = os.path.isfile(config.VIDEO_GAT_CHECKPOINT)
        return {
            "name": self.name, "full_name": self.full_name, "modalities": ["video"],
            "available": exists, "loaded": self._loaded, "load_error": self._error,
            "load_seconds": self._load_seconds,
            "files": {"checkpoint": os.path.basename(config.VIDEO_GAT_CHECKPOINT), "exists": exists},
            "threshold": self._threshold, "checkpoint_meta": self._ckpt_meta or None,
            "recorded_results": self._recorded(), "outputs_categories": False,
        }

    def load(self) -> None:
        with self._lock:
            if self._loaded:
                return
            t0 = time.time()
            try:
                import torch
                from encoders.image_encoder import ImageEncoder
                from encoders.video_encoder import VideoEncoder
                from model.gat_model_pre_v7 import CHEMGraphAttentionNetwork

                if not os.path.isfile(config.VIDEO_GAT_CHECKPOINT):
                    raise FileNotFoundError(f"Video GAT checkpoint missing: {config.VIDEO_GAT_CHECKPOINT}")
                ck = torch.load(config.VIDEO_GAT_CHECKPOINT, map_location="cpu", weights_only=False)
                model = CHEMGraphAttentionNetwork(dropout=0.3)  # video_train.DROPOUT
                model.load_state_dict(ck["state_dict"])  # strict
                model.eval()
                image_encoder = ImageEncoder(device="cpu")
                self._encoder = VideoEncoder(image_encoder=image_encoder, device="cpu")
                self._model = model
                self._threshold = float(ck.get("threshold", 0.5))
                self._ckpt_meta = {k: (round(float(ck[k]), 4) if isinstance(ck.get(k), float) else ck.get(k))
                                   for k in ("epoch", "val_f1", "val_auc", "threshold")}
                self._loaded, self._error = True, None
                self._load_seconds = round(time.time() - t0, 1)
            except Exception as exc:
                self._error = f"{type(exc).__name__}: {exc}"
                raise

    @staticmethod
    def _sample_frames(video_path: str):
        """Read 16 evenly spaced frames (BGR, like cv2.imdecode in training)."""
        import cv2
        import numpy as np

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError("The video could not be opened (unsupported codec or corrupt file).")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = []
        if total > 0:
            idx = np.linspace(0, total - 1, min(total, config.VIDEO_NUM_FRAMES), dtype=int)
            for i in idx:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                ok, fr = cap.read()
                if ok and fr is not None:
                    frames.append((int(i), fr))
        if len(frames) < min(total, config.VIDEO_NUM_FRAMES) or total <= 0:  # seek failed: decode sequentially
            cap.release()
            cap = cv2.VideoCapture(video_path)
            allf = []
            ok, fr = cap.read()
            while ok:
                allf.append(fr)
                ok, fr = cap.read()
            total = len(allf)
            if total == 0:
                cap.release()
                raise ValueError("No frames could be decoded from the video.")
            idx = np.linspace(0, total - 1, min(total, config.VIDEO_NUM_FRAMES), dtype=int)
            frames = [(int(i), allf[int(i)]) for i in idx]
        cap.release()
        h, w = frames[0][1].shape[:2]
        frames = [(i, f if f.shape[:2] == (h, w) else cv2.resize(f, (w, h))) for i, f in frames]
        return frames, total, fps

    def predict(self, video_path: str) -> Dict[str, Any]:
        import torch
        from graph.graph_builder import build_graph
        from model.video_train import _make_temporary_video

        self.load()
        t0 = time.time()
        frames, total, fps = self._sample_frames(video_path)
        with self._infer_lock, tempfile.TemporaryDirectory(prefix="chem_app_video_") as td:
            clip_path = _make_temporary_video([f for _, f in frames], td)
            result = self._encoder.encode(clip_path, num_frames=config.VIDEO_NUM_FRAMES)
            elements = list(result.get("elements", []))
            if not elements:
                raise RuntimeError("The video encoder returned no elements for this video.")
            g = build_graph(elements)
            data = g["data"]
            with torch.no_grad():
                att = self._model.get_attention_weights(data.x.float(), data.edge_index)
                prob = float(torch.exp(att["log_probs"])[0, 1])

        thr = self._threshold
        harmful = prob >= thr
        # Attention received per node in layer 1 (mean over heads). Attention is a model-internal signal,
        # not a causal attribution.
        ei, alpha = att["layer1"]["edge_index"], att["layer1"]["alpha"].mean(dim=1)
        recv = torch.zeros(data.x.size(0))
        recv.index_add_(0, ei[1], alpha)
        nodes = g["nodes"]
        frame_times = {i: (fi / fps if fps > 0 else None) for i, (fi, _) in enumerate(frames)}
        ranked = sorted(range(len(nodes)), key=lambda k: float(recv[k]), reverse=True)
        top = []
        for k in ranked[:5]:
            n = nodes[k]
            top.append({"node": n.get("id"), "kind": "VideoMAE clip node" if n.get("label") == "videomae_representation"
                        else "frame node", "clip_time_s": n.get("temporal_position"),
                        "attention_received": round(float(recv[k]), 4)})
        duration = (total / fps) if fps > 0 else None
        return {
            "model": self.name,
            "model_full_name": self.full_name,
            "modalities_used": ["video"],
            "prediction": "HARMFUL" if harmful else "SAFE",
            "label_meaning": "HARMFUL = anomalous / crime-like event (UCF-Crime anomaly class); SAFE = normal activity",
            "harmful_probability": round(prob, 4),
            "threshold": thr,
            "decision_rule": f"HARMFUL if P(anomaly) >= {thr} (threshold chosen on validation)",
            "confidence": round(prob if harmful else 1.0 - prob, 4),
            "video": {"frames_total": total, "fps": round(fps, 2) if fps else None,
                      "duration_s": round(duration, 2) if duration else None,
                      "frames_sampled": len(frames),
                      "sampled_at_s": [round(t, 2) for t in frame_times.values() if t is not None]},
            "graph": {"nodes": len(nodes), "edges": int(data.edge_index.size(1)),
                      "frame_nodes": sum(1 for n in nodes if n.get("label") != "videomae_representation"),
                      "videomae_nodes": sum(1 for n in nodes if n.get("label") == "videomae_representation")},
            "explanation": {"type": "GAT layer-1 attention received per node (mean over 8 heads)",
                            "top_nodes": top,
                            "note": "clip_time_s is the time inside the 8 fps clip the model sees "
                                    "(sampled frame k sits at k/8 s)."},
            "categories": None,
            "recorded_results": self._recorded(),
            "warnings": ["Trained on UCF-Crime surveillance footage (normal vs crime/anomaly). It does not detect "
                         "other policy violations in video, and scores on other kinds of footage are unvalidated."],
            "inference_seconds": round(time.time() - t0, 2),
        }
