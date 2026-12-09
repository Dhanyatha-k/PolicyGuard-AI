import os
import re
import zipfile
from collections import Counter

ZIP_PATH = r"E:\policy-guard-data\ucf_crime\archive.zip"

# Each source video is represented by many PNG frames.
# Example:
# Test/Abuse/Abuse028_x264_0.png
# Test/Abuse/Abuse028_x264_10.png

pattern = re.compile(
    r"^(Train|Test)/([^/]+)/(.+?)_(\d+)\.png$",
    re.IGNORECASE,
)

videos = set()

with zipfile.ZipFile(ZIP_PATH, "r") as z:
    for name in z.namelist():
        match = pattern.match(name)

        if not match:
            continue

        split = match.group(1)
        category = match.group(2)
        video_name = match.group(3)

        key = (
            split,
            category,
            video_name,
        )

        videos.add(key)


counts = Counter()

for split, category, video_name in videos:
    if "normal" in category.lower():
        label_type = "normal"
    else:
        label_type = "anomaly"

    counts[
        (split.lower(), label_type)
    ] += 1


print("=" * 60)
print("UCF-CRIME DATASET AUDIT")
print("=" * 60)

print(
    "Train normal :",
    counts[("train", "normal")],
)

print(
    "Train anomaly:",
    counts[("train", "anomaly")],
)

print(
    "Test normal  :",
    counts[("test", "normal")],
)

print(
    "Test anomaly :",
    counts[("test", "anomaly")],
)

print(
    "Total videos :",
    len(videos),
)

print()
print("Category counts:")

category_counts = Counter(
    (split, category)
    for split, category, _ in videos
)

for (split, category), count in sorted(
    category_counts.items()
):
    print(
        f"{split:5s} | "
        f"{category:25s} | "
        f"{count}"
    )