import os
import re
import zipfile
import tempfile

import cv2
import numpy as np
import torch

from encoders.image_encoder import ImageEncoder
from encoders.video_encoder import VideoEncoder
from graph.graph_builder import build_graph


ZIP_PATH = r"E:\policy-guard-data\ucf_crime\archive.zip"

# Selected video sequence for the smoke test.
VIDEO_PREFIX = "Test/NormalVideos/Normal_Videos_003_x264"

NUM_FRAMES = 16
OUTPUT_FPS = 8


def frame_number(name: str) -> int:
    """
    Extract the numeric frame index from names like:
        Abuse028_x264_0.png
        Abuse028_x264_1010.png
    """
    base = os.path.basename(name)
    match = re.search(r"_(\d+)\.png$", base)

    if not match:
        return -1

    return int(match.group(1))


def get_frame_names(zip_file: zipfile.ZipFile):
    """Get all frame files for the selected source video."""

    names = [
        name
        for name in zip_file.namelist()
        if name.startswith(VIDEO_PREFIX + "_")
        and name.lower().endswith(".png")
    ]

    names.sort(key=frame_number)

    return names


def sample_names(names, count):
    """Evenly sample frame names."""

    if not names:
        return []

    if len(names) <= count:
        return names

    indices = np.linspace(
        0,
        len(names) - 1,
        count,
        dtype=int,
    )

    return [names[int(i)] for i in indices]


def main():
    print("=" * 70)
    print("CHEM VIDEO BRANCH SMOKE TEST")
    print("=" * 70)

    # ------------------------------------------------------------------ #
    # Open ZIP
    # ------------------------------------------------------------------ #

    print(f"Opening: {ZIP_PATH}")

    with zipfile.ZipFile(
        ZIP_PATH,
        "r",
    ) as z:

        all_names = get_frame_names(z)

        print(
            f"Frames found for {VIDEO_PREFIX}: "
            f"{len(all_names)}"
        )

        if not all_names:
            raise RuntimeError(
                "No frames found for the selected video sequence."
            )

        selected = sample_names(
            all_names,
            NUM_FRAMES,
        )

        print(
            f"Selected {len(selected)} frames:"
        )

        for name in selected:
            print(
                "  ",
                name,
            )

        # -------------------------------------------------------------- #
        # Temporary reconstructed video
        # -------------------------------------------------------------- #

        with tempfile.TemporaryDirectory(
            prefix="chem_video_test_"
        ) as temp_dir:

            images = []

            for name in selected:

                raw = z.read(name)

                buffer = np.frombuffer(
                    raw,
                    dtype=np.uint8,
                )

                image = cv2.imdecode(
                    buffer,
                    cv2.IMREAD_COLOR,
                )

                if image is None:
                    raise RuntimeError(
                        f"Could not decode frame: {name}"
                    )

                images.append(
                    image
                )

            height, width = images[0].shape[:2]

            video_path = os.path.join(
                temp_dir,
                "test_clip.avi",
            )

            fourcc = cv2.VideoWriter_fourcc(
                *"MJPG"
            )

            writer = cv2.VideoWriter(
                video_path,
                fourcc,
                OUTPUT_FPS,
                (width, height),
            )

            if not writer.isOpened():
                raise RuntimeError(
                    "OpenCV could not create the temporary AVI."
                )

            for image in images:
                writer.write(
                    image
                )

            writer.release()

            print()
            print(
                "Temporary video created:"
            )
            print(
                video_path
            )

            # ---------------------------------------------------------- #
            # Load encoders
            # ---------------------------------------------------------- #

            print()
            print(
                "Loading ImageEncoder..."
            )

            image_encoder = ImageEncoder(
                device="cpu"
            )

            print(
                "Loading VideoEncoder..."
            )

            video_encoder = VideoEncoder(
                image_encoder=image_encoder,
                device="cpu",
            )

            # ---------------------------------------------------------- #
            # Encode video
            # ---------------------------------------------------------- #

            print()
            print(
                "Running VideoEncoder..."
            )

            result = video_encoder.encode(
                video_path,
                num_frames=16,
            )

            elements = result.get(
                "elements",
                [],
            )

            harm_score = result.get(
                "harm_score",
                0.0,
            )

            print()
            print(
                "===== VIDEO ENCODER RESULT ====="
            )

            print(
                "Elements:",
                len(elements),
            )

            print(
                "Harm score:",
                harm_score,
            )

            print(
                "Modality:",
                result.get(
                    "modality"
                ),
            )

            if not elements:
                raise RuntimeError(
                    "VideoEncoder returned zero elements."
                )

            print()
            print(
                "First elements:"
            )

            for element in elements[:5]:
                print(
                    {
                        "id": element.get("id"),
                        "type": element.get("type"),
                        "modality": element.get("modality"),
                        "label": element.get("label"),
                        "temporal_position":
                            element.get(
                                "temporal_position"
                            ),
                    }
                )

            # ---------------------------------------------------------- #
            # Build CCG graph
            # ---------------------------------------------------------- #

            print()
            print(
                "Building CCG graph..."
            )

            # NormalVideos = label 0
            # All other UCF-Crime categories = anomaly label 1
            label = (
                0
                if "NormalVideos" in VIDEO_PREFIX
                else 1
            )

            graph_result = build_graph(
                elements,
                label=label,
            )

            graph = graph_result[
                "data"
            ]

            print()
            print(
                "===== VIDEO CCG RESULT ====="
            )

            print(
                "Nodes:",
                graph.x.shape,
            )

            print(
                "Edges:",
                graph.edge_index.shape,
            )

            print(
                "Label:",
                graph.y,
            )

            print()
            print(
                "VIDEO BRANCH SMOKE TEST PASSED."
            )


if __name__ == "__main__":
    main()