from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter

from model.train import _load_samples


DATA_DIR = r"data\hateful_memes\hateful_memes"


def normalize_text(text: str) -> str:
    text = text or ""
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def image_hash(path: str) -> str | None:
    if not path or not os.path.isfile(path):
        return None

    digest = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def summarize(name, samples):
    labels = Counter(
        int(s["label"])
        for s in samples
    )

    lengths = [
        len(
            normalize_text(
                s.get("text", "")
            )
        )
        for s in samples
    ]

    print()
    print(name)
    print("Samples:", len(samples))
    print("Labels:", dict(labels))

    if lengths:
        print(
            "Text length mean:",
            round(
                sum(lengths) / len(lengths),
                2,
            ),
        )

        print(
            "Text length min:",
            min(lengths),
        )

        print(
            "Text length max:",
            max(lengths),
        )


def main():

    print("=" * 70)
    print("HATEFUL MEMES TRAIN / VALIDATION SPLIT AUDIT")
    print("=" * 70)

    train = _load_samples(
        "train",
        DATA_DIR,
    )

    val = _load_samples(
        "dev",
        DATA_DIR,
    )

    if not train or not val:
        raise RuntimeError(
            "Could not load train/dev samples."
        )

    summarize(
        "TRAIN",
        train,
    )

    summarize(
        "VALIDATION",
        val,
    )

    train_text = {
        normalize_text(
            s.get("text", "")
        )
        for s in train
        if normalize_text(
            s.get("text", "")
        )
    }

    val_text = {
        normalize_text(
            s.get("text", "")
        )
        for s in val
        if normalize_text(
            s.get("text", "")
        )
    }

    text_overlap = (
        train_text & val_text
    )

    print()
    print(
        "Exact normalized text overlap:",
        len(text_overlap),
    )

    train_hashes = set()

    for sample in train:

        h = image_hash(
            sample.get("img")
        )

        if h:
            train_hashes.add(h)

    val_hashes = set()

    for sample in val:

        h = image_hash(
            sample.get("img")
        )

        if h:
            val_hashes.add(h)

    image_overlap = (
        train_hashes & val_hashes
    )

    print(
        "Exact image hash overlap:",
        len(image_overlap),
    )

    train_ids = {
        str(s.get("id"))
        for s in train
    }

    val_ids = {
        str(s.get("id"))
        for s in val
    }

    print(
        "Sample ID overlap:",
        len(
            train_ids & val_ids
        ),
    )

    print()
    print("=" * 70)
    print("SPLIT AUDIT COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()