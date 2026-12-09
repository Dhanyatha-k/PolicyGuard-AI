import os
import re
import zipfile
import tempfile

import cv2
import numpy as np

from encoders.image_encoder import ImageEncoder
from encoders.video_encoder import VideoEncoder


ZIP_PATH = r"E:\policy-guard-data\ucf_crime\archive.zip"

NUM_FRAMES = 16
OUTPUT_FPS = 8

NORMAL_PREFIXES = [
    "Test/NormalVideos/Normal_Videos_003_x264",
    "Test/NormalVideos/Normal_Videos_006_x264",
    "Test/NormalVideos/Normal_Videos_010_x264",
    "Test/NormalVideos/Normal_Videos_014_x264",
    "Test/NormalVideos/Normal_Videos_015_x264",
    "Test/NormalVideos/Normal_Videos_018_x264",
    "Test/NormalVideos/Normal_Videos_019_x264",
    "Test/NormalVideos/Normal_Videos_024_x264",
    "Test/NormalVideos/Normal_Videos_025_x264",
    "Test/NormalVideos/Normal_Videos_027_x264",
]

ANOMALY_PREFIXES = [
    "Test/Abuse/Abuse028_x264",
    "Test/Abuse/Abuse030_x264",
    "Test/Arrest/Arrest001_x264",
    "Test/Arrest/Arrest007_x264",
    "Test/Arrest/Arrest024_x264",
    "Test/Arrest/Arrest030_x264",
    "Test/Arson/Arson007_x264",
    "Test/Assault/Assault001_x264",
    "Test/Burglary/Burglary001_x264",
    "Test/Fighting/Fighting001_x264",
]


def frame_number(name):
    base = os.path.basename(name)
    match = re.search(r"_(\d+)\.png$", base)
    return int(match.group(1)) if match else -1


def get_frames(z, prefix):
    names = [
        n for n in z.namelist()
        if n.startswith(prefix + "_")
        and n.lower().endswith(".png")
    ]
    names.sort(key=frame_number)
    return names


def sample_names(names, count):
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


def process_video(z, prefix, video_encoder):
    names = sample_names(
        get_frames(z, prefix),
        NUM_FRAMES,
    )

    if not names:
        raise RuntimeError(
            f"No frames found for {prefix}"
        )

    images = []

    for name in names:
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
                f"Could not decode {name}"
            )

        images.append(image)

    height, width = images[0].shape[:2]

    with tempfile.TemporaryDirectory(
        prefix="chem_video_batch_"
    ) as temp_dir:

        video_path = os.path.join(
            temp_dir,
            "clip.avi",
        )

        writer = cv2.VideoWriter(
            video_path,
            cv2.VideoWriter_fourcc(*"MJPG"),
            OUTPUT_FPS,
            (width, height),
        )

        if not writer.isOpened():
            raise RuntimeError(
                "Could not create temporary AVI."
            )

        for image in images:
            writer.write(image)

        writer.release()

        result = video_encoder.encode(
            video_path,
            num_frames=NUM_FRAMES,
        )

    return result


def main():
    print("=" * 70)
    print("CHEM VIDEO 20-SAMPLE DIAGNOSTIC")
    print("=" * 70)

    image_encoder = ImageEncoder(
        device="cpu"
    )

    video_encoder = VideoEncoder(
        image_encoder=image_encoder,
        device="cpu",
    )

    normal_scores = []
    anomaly_scores = []

    with zipfile.ZipFile(
        ZIP_PATH,
        "r",
    ) as z:

        print()
        print("NORMAL VIDEOS")
        print("-" * 70)

        for i, prefix in enumerate(
            NORMAL_PREFIXES,
            1,
        ):

            result = process_video(
                z,
                prefix,
                video_encoder,
            )

            score = float(
                result.get(
                    "harm_score",
                    0.0,
                )
            )

            normal_scores.append(score)

            print(
                f"{i:2d}. {prefix} -> "
                f"harm_score={score:.4f}"
            )

        print()
        print("ANOMALY VIDEOS")
        print("-" * 70)

        for i, prefix in enumerate(
            ANOMALY_PREFIXES,
            1,
        ):

            result = process_video(
                z,
                prefix,
                video_encoder,
            )

            score = float(
                result.get(
                    "harm_score",
                    0.0,
                )
            )

            anomaly_scores.append(score)

            print(
                f"{i:2d}. {prefix} -> "
                f"harm_score={score:.4f}"
            )

    normal_mean = sum(normal_scores) / len(
        normal_scores
    )

    anomaly_mean = sum(anomaly_scores) / len(
        anomaly_scores
    )

    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print(
        f"Normal mean harm score : {normal_mean:.4f}"
    )

    print(
        f"Anomaly mean harm score: {anomaly_mean:.4f}"
    )

    print(
        f"Difference              : "
        f"{anomaly_mean - normal_mean:.4f}"
    )

    print(
        f"Normal min/max          : "
        f"{min(normal_scores):.4f} / "
        f"{max(normal_scores):.4f}"
    )

    print(
        f"Anomaly min/max         : "
        f"{min(anomaly_scores):.4f} / "
        f"{max(anomaly_scores):.4f}"
    )


if __name__ == "__main__":
    main()