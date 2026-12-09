#!/usr/bin/env python3
"""Loader utilities for the Facebook Hateful Memes dataset."""

from __future__ import annotations

import json
import os
from typing import Any, Iterator


# Dataset split files.
# The official/community mirror used by this project may provide:
#   train.jsonl
#   dev_seen.jsonl + dev_unseen.jsonl
#   test_seen.jsonl + test_unseen.jsonl
_SPLIT_FILENAMES: dict[str, list[str]] = {
    "train": ["train.jsonl"],
    "dev": ["dev.jsonl", "dev_seen.jsonl", "dev_unseen.jsonl"],
    "test": ["test.jsonl", "test_seen.jsonl", "test_unseen.jsonl"],
}


def _log(message: str) -> None:
    """Print a namespaced progress line."""
    print(f"[CHEM][hateful_memes] {message}")


def _resolve_split_files(data_dir: str, split: str) -> list[str]:
    """Locate all available JSONL files belonging to a split."""

    if split not in _SPLIT_FILENAMES:
        raise ValueError(
            f"Unknown split {split!r}. "
            f"Expected one of {list(_SPLIT_FILENAMES)}."
        )

    abs_root = os.path.abspath(os.path.expanduser(data_dir))

    if not os.path.isdir(abs_root):
        raise FileNotFoundError(
            f"Hateful Memes data directory not found: {abs_root}\n"
            "Obtain the dataset first."
        )

    # Prefer the canonical single-file split when it exists.
    canonical = os.path.join(abs_root, f"{split}.jsonl")
    if os.path.isfile(canonical):
        return [canonical]

    # Otherwise combine all available seen/unseen files.
    paths = []

    for candidate in _SPLIT_FILENAMES[split]:
        path = os.path.join(abs_root, candidate)
        if os.path.isfile(path):
            paths.append(path)

    if not paths:
        raise FileNotFoundError(
            f"No split files for {split!r} found in {abs_root}. "
            f"Looked for: {_SPLIT_FILENAMES[split]}"
        )

    return paths


def load_hateful_memes(
    data_dir: str,
    split: str = "train",
) -> Iterator[dict[str, Any]]:
    """Yield normalised Hateful Memes samples for a split.

    For distributions containing seen/unseen files, both files are loaded.
    """

    split_files = _resolve_split_files(data_dir, split)
    abs_root = os.path.abspath(os.path.expanduser(data_dir))

    _log(
        f"Loading split '{split}' from "
        f"{len(split_files)} file(s): "
        f"{', '.join(os.path.basename(p) for p in split_files)}"
    )

    count = 0
    skipped = 0

    for split_file in split_files:
        with open(split_file, "r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                line = line.strip()

                if not line:
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    skipped += 1
                    _log(
                        f"Skipping malformed JSON in "
                        f"{os.path.basename(split_file)} line {line_no}: {exc}"
                    )
                    continue

                rel_img = record.get("img", "")

                if rel_img:
                    abs_img = os.path.abspath(
                        os.path.join(abs_root, rel_img)
                    )
                else:
                    abs_img = ""

                yield {
                    "id": str(record.get("id", line_no)),
                    "img": abs_img,
                    "text": record.get("text", ""),
                    "label": (
                        int(record["label"])
                        if "label" in record
                        else -1
                    ),
                }

                count += 1

    _log(
        f"Yielded {count} samples from '{split}' "
        f"({skipped} malformed lines skipped)."
    )


class HatefulMemesDataset:
    """Indexable in-memory wrapper around a Hateful Memes split."""

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
    ) -> None:
        """Load and cache a split."""

        self.data_dir = os.path.abspath(
            os.path.expanduser(data_dir)
        )
        self.split = split

        self.samples: list[dict[str, Any]] = list(
            load_hateful_memes(self.data_dir, split)
        )

        _log(
            f"HatefulMemesDataset ready: "
            f"{len(self.samples)} samples ('{split}')."
        )

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return one sample."""
        return self.samples[index]

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Iterate over samples."""
        return iter(self.samples)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Inspect a Hateful Memes split."
    )
    parser.add_argument(
        "data_dir",
        help="Hateful Memes dataset root.",
    )
    parser.add_argument(
        "--split",
        default="train",
        choices=["train", "dev", "test"],
    )
    parser.add_argument(
        "--n",
        type=int,
        default=3,
        help="How many samples to show.",
    )

    args = parser.parse_args()

    dataset = HatefulMemesDataset(
        args.data_dir,
        args.split,
    )

    for i in range(min(args.n, len(dataset))):
        print(dataset[i])