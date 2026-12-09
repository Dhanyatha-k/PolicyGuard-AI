"""
CHEM video encoder.

Video representation:
    1. Sample frames from a video.
    2. Reuse the existing ImageEncoder (CLIP) on every sampled frame.
    3. Encode the complete temporal clip with the pretrained VideoMAE backbone
       (MCG-NJU/videomae-base).
    4. Add the resulting 768-d video embedding as a temporal/global video element.

Important:
    MCG-NJU/videomae-base is a self-supervised VideoMAE backbone. It is NOT
    treated as a pretrained UCF-Crime anomaly classifier and does not use
    LABEL_0 / LABEL_1 classification outputs.

Every frame-derived element carries a temporal_position.
The global VideoMAE element is placed at the temporal midpoint.

Public API
----------
VideoEncoder(image_encoder=None, config_path=None, device=None)

VideoEncoder.encode(video_path, num_frames=16) -> dict
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from utils.config import load_policy_config
from utils.embeddings import to_fixed_dim
from encoders.image_encoder import ImageEncoder


class VideoEncoder:
    """Encode a video into CHEM video elements.

    The encoder combines:

    - Per-frame CLIP elements from the existing ImageEncoder.
    - A 768-d temporal representation from the pretrained VideoMAE backbone.

    VideoMAE is used as a feature extractor, not as a binary classifier.
    """

    modality = "video"

    def __init__(
        self,
        image_encoder: Optional[ImageEncoder] = None,
        config_path: Optional[str] = None,
        device: Optional[str] = None,
    ):
        """Initialize the video encoder."""

        import torch

        from transformers import (
            VideoMAEImageProcessor,
            VideoMAEModel,
        )

        self._config_path = config_path
        self._config = load_policy_config(
            config_path
        )

        self.device = (
            device
            or (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )
        )

        self._torch = torch

        # --------------------------------------------------------------- #
        # Reuse the existing CLIP ImageEncoder
        # --------------------------------------------------------------- #

        if image_encoder is not None:
            print(
                "[CHEM][video_encoder] "
                "Reusing provided ImageEncoder."
            )

            self._image_encoder = image_encoder

        else:
            print(
                "[CHEM][video_encoder] "
                "No ImageEncoder provided; building one."
            )

            self._image_encoder = ImageEncoder(
                config_path=config_path,
                device=self.device,
            )

        # --------------------------------------------------------------- #
        # VideoMAE backbone
        # --------------------------------------------------------------- #

        print(
            "[CHEM][video_encoder] "
            "Loading VideoMAE backbone "
            "MCG-NJU/videomae-base "
            f"on device={self.device} ..."
        )

        self._processor = VideoMAEImageProcessor.from_pretrained(
            "MCG-NJU/videomae-base"
        )

        self._model = VideoMAEModel.from_pretrained(
            "MCG-NJU/videomae-base"
        ).to(
            self.device
        )

        self._model.eval()

        self._video_feature_dim = int(
            self._model.config.hidden_size
        )

        if self._video_feature_dim != 768:
            raise ValueError(
                "VideoMAE hidden size must be 768 for CHEM "
                f"graph compatibility, got "
                f"{self._video_feature_dim}."
            )

        print(
            "[CHEM][video_encoder] "
            "VideoMAE backbone ready. "
            f"hidden_size={self._video_feature_dim}"
        )

    # ------------------------------------------------------------------ #
    # Frame reading
    # ------------------------------------------------------------------ #

    def _read_frames(
        self,
        video_path: str,
        num_frames: int,
    ) -> Tuple[List[Any], List[float]]:
        """Sample frames at regular intervals."""

        # --------------------------------------------------------------- #
        # Attempt 1: decord
        # --------------------------------------------------------------- #

        try:
            import decord
            from PIL import Image

            decord.bridge.set_bridge(
                "native"
            )

            vr = decord.VideoReader(
                video_path
            )

            total = len(vr)

            fps = (
                float(
                    vr.get_avg_fps()
                )
                or 25.0
            )

            if total == 0:
                return [], []

            indices = self._even_indices(
                total,
                num_frames,
            )

            batch = vr.get_batch(
                indices
            ).asnumpy()

            frames = [
                Image.fromarray(
                    batch[i]
                ).convert(
                    "RGB"
                )
                for i in range(
                    len(indices)
                )
            ]

            timestamps = [
                idx / fps
                for idx in indices
            ]

            print(
                "[CHEM][video_encoder] "
                f"Read {len(frames)} frames via decord."
            )

            return frames, timestamps

        except Exception as exc:

            print(
                "[CHEM][video_encoder] "
                f"decord unavailable/failed "
                f"({exc}); trying cv2."
            )

        # --------------------------------------------------------------- #
        # Attempt 2: OpenCV
        # --------------------------------------------------------------- #

        try:
            import cv2
            from PIL import Image

            cap = cv2.VideoCapture(
                video_path
            )

            total = int(
                cap.get(
                    cv2.CAP_PROP_FRAME_COUNT
                )
            ) or 0

            fps = (
                float(
                    cap.get(
                        cv2.CAP_PROP_FPS
                    )
                )
                or 25.0
            )

            frames: List[Any] = []
            timestamps: List[float] = []

            if total <= 0:

                ok, frame = cap.read()

                sequence = []

                while ok:
                    sequence.append(
                        frame
                    )

                    ok, frame = cap.read()

                total = len(
                    sequence
                )

                indices = self._even_indices(
                    total,
                    num_frames,
                )

                for idx in indices:

                    rgb = cv2.cvtColor(
                        sequence[idx],
                        cv2.COLOR_BGR2RGB,
                    )

                    frames.append(
                        Image.fromarray(
                            rgb
                        ).convert(
                            "RGB"
                        )
                    )

                    timestamps.append(
                        idx / fps
                    )

            else:

                indices = self._even_indices(
                    total,
                    num_frames,
                )

                for idx in indices:

                    cap.set(
                        cv2.CAP_PROP_POS_FRAMES,
                        idx,
                    )

                    ok, frame = cap.read()

                    if not ok:
                        continue

                    rgb = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB,
                    )

                    frames.append(
                        Image.fromarray(
                            rgb
                        ).convert(
                            "RGB"
                        )
                    )

                    timestamps.append(
                        idx / fps
                    )

            cap.release()

            print(
                "[CHEM][video_encoder] "
                f"Read {len(frames)} frames via cv2."
            )

            return frames, timestamps

        except Exception as exc:

            print(
                "[CHEM][video_encoder] "
                f"cv2 unavailable/failed "
                f"({exc}); trying torchvision."
            )

        # --------------------------------------------------------------- #
        # Attempt 3: torchvision
        # --------------------------------------------------------------- #

        try:
            import torchvision
            from PIL import Image

            vframes, _aframes, info = (
                torchvision.io.read_video(
                    video_path,
                    pts_unit="sec",
                )
            )

            total = int(
                vframes.shape[0]
            )

            fps = (
                float(
                    info.get(
                        "video_fps",
                        25.0,
                    )
                )
                or 25.0
            )

            if total == 0:
                return [], []

            indices = self._even_indices(
                total,
                num_frames,
            )

            frames = [
                Image.fromarray(
                    vframes[idx].numpy()
                ).convert(
                    "RGB"
                )
                for idx in indices
            ]

            timestamps = [
                idx / fps
                for idx in indices
            ]

            print(
                "[CHEM][video_encoder] "
                f"Read {len(frames)} frames via torchvision."
            )

            return frames, timestamps

        except Exception as exc:

            print(
                "[CHEM][video_encoder] "
                f"torchvision unavailable/failed "
                f"({exc})."
            )

        print(
            "[CHEM][video_encoder] "
            "No frame reader succeeded; "
            "returning no frames."
        )

        return [], []

    # ------------------------------------------------------------------ #
    # Frame sampling
    # ------------------------------------------------------------------ #

    @staticmethod
    def _even_indices(
        total: int,
        num_frames: int,
    ) -> List[int]:
        """Return evenly spaced frame indices."""

        if total <= 0:
            return []

        if total <= num_frames:
            return list(
                range(total)
            )

        step = (
            total
            / float(num_frames)
        )

        return [
            min(
                total - 1,
                int(
                    round(
                        i * step
                    )
                ),
            )
            for i in range(
                num_frames
            )
        ]

    # ------------------------------------------------------------------ #
    # VideoMAE representation
    # ------------------------------------------------------------------ #

    def _encode_video_representation(
        self,
        frames: List[Any],
    ) -> Any:
        """Encode the temporal clip into one 768-d embedding."""

        torch = self._torch

        if not frames:
            return torch.zeros(
                self._video_feature_dim,
                dtype=torch.float32,
            )

        # VideoMAE expects a fixed 16-frame temporal clip.
        needed = 16

        if len(frames) >= needed:

            selected = frames[
                :needed
            ]

        else:

            selected = (
                frames
                + [
                    frames[-1]
                ]
                * (
                    needed
                    - len(frames)
                )
            )

        # The processor expects the frame sequence.
        inputs = self._processor(
            selected,
            return_tensors="pt",
        )

        inputs = {
            key: value.to(
                self.device
            )
            for key, value in inputs.items()
        }

        with torch.no_grad():

            outputs = self._model(
                **inputs
            )

        # [1, tokens, hidden_size]
        hidden = outputs.last_hidden_state

        # Mean over temporal/spatial tokens.
        embedding = hidden.mean(
            dim=1
        ).squeeze(
            0
        )

        embedding = embedding.float()

        return embedding

    # ------------------------------------------------------------------ #
    # Main encode
    # ------------------------------------------------------------------ #

    def encode(
        self,
        video_path: str,
        num_frames: int = 16,
    ) -> Dict[str, Any]:
        """Encode one video into CHEM elements."""

        print(
            "[CHEM][video_encoder] "
            f"encode() path={video_path} "
            f"num_frames={num_frames}"
        )

        frames, timestamps = (
            self._read_frames(
                video_path,
                num_frames,
            )
        )

        if not frames:

            print(
                "[CHEM][video_encoder] "
                "No frames decoded; empty result."
            )

            return {
                "elements": [],
                "harm_score": 0.0,
                "modality": self.modality,
            }

        elements: List[
            Dict[str, Any]
        ] = []

        element_index = 0

        frame_harm_score = 0.0

        # --------------------------------------------------------------- #
        # Per-frame CLIP elements
        # --------------------------------------------------------------- #

        for frame, timestamp in zip(
            frames,
            timestamps,
        ):

            try:

                frame_result = (
                    self._image_encoder.encode(
                        frame
                    )
                )

            except Exception as exc:

                print(
                    "[CHEM][video_encoder] "
                    f"Frame CLIP failed at "
                    f"t={timestamp:.2f}s: {exc}"
                )

                continue

            frame_harm_score = max(
                frame_harm_score,
                float(
                    frame_result.get(
                        "harm_score",
                        0.0,
                    )
                ),
            )

            for frame_element in frame_result.get(
                "elements",
                [],
            ):

                element = dict(
                    frame_element
                )

                element[
                    "id"
                ] = (
                    f"video_{element_index}"
                )

                element[
                    "type"
                ] = "video"

                element[
                    "modality"
                ] = self.modality

                element[
                    "temporal_position"
                ] = float(
                    timestamp
                )

                elements.append(
                    element
                )

                element_index += 1

        # --------------------------------------------------------------- #
        # VideoMAE global temporal feature
        # --------------------------------------------------------------- #

        try:

            video_embedding = (
                self._encode_video_representation(
                    frames
                )
            )

        except Exception as exc:

            print(
                "[CHEM][video_encoder] "
                f"VideoMAE feature extraction failed: {exc}"
            )

            # Keep a safe fallback so the frame branch can still work.
            video_embedding = self._torch.zeros(
                self._video_feature_dim,
                dtype=self._torch.float32,
            )

        midpoint = (
            float(
                timestamps[
                    len(timestamps) // 2
                ]
            )
            if timestamps
            else 0.0
        )

        video_element = {
            "id": (
                f"video_global_{element_index}"
            ),
            "label": "videomae_representation",
            "type": "video",
            "embedding": video_embedding,
            "confidence": 1.0,
            "harmful_signal": bool(
                frame_harm_score > 0.0
            ),
            "full_label": (
                "VideoMAE temporal video representation"
            ),
            "modality": self.modality,
            "temporal_position": midpoint,
        }

        elements.append(
            video_element
        )

        print(
            "[CHEM][video_encoder] "
            f"-> temporal_feature_dim="
            f"{len(video_embedding)} "
            f"frame_harm_score="
            f"{frame_harm_score:.4f} "
            f"elements={len(elements)}"
        )

        return {
            "elements": elements,
            "harm_score": float(
                frame_harm_score
            ),
            "modality": self.modality,
        }