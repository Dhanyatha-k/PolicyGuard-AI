"""
CHEM dynamic UCF-Crime video training pipeline.

Pipeline:
    UCF-Crime frame archive (.zip)
        -> automatic video-sequence discovery
        -> Train/Validation/Test split by VIDEO sequence
        -> CLIP frame elements + VideoMAE 768-d temporal representation
        -> Content Composition Graph (CCG)
        -> CHEM GAT
        -> early stopping
        -> validation threshold selection
        -> one final untouched test evaluation

Important:
    - No hardcoded video filenames.
    - No frame-level train/test leakage.
    - UCF-Crime's existing Train/Test structure is respected.
    - Validation is created only from the Train split.
    - Graph preprocessing is resumably cached.
    - Missing/corrupt samples are skipped and reported.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import zipfile
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch import nn

from graph.graph_builder import build_graph
from model.gat_model import CHEMGraphAttentionNetwork


# ============================================================================
# Configuration
# ============================================================================

ZIP_PATH_DEFAULT = r"E:\policy-guard-data\ucf_crime\archive.zip"

CACHE_DIR_DEFAULT = r"E:\policy-guard-data\chem_video_graph_cache"

CHECKPOINT_DIR = os.path.normpath(
    os.path.join(
        os.path.dirname(__file__),
        "checkpoints",
    )
)

BEST_CHECKPOINT = os.path.join(
    CHECKPOINT_DIR,
    "best_video_gat.pt",
)

LEARNING_RATE = 0.001
WEIGHT_DECAY = 5e-4

DROPOUT = 0.3

DEFAULT_EPOCHS = 20
DEFAULT_BATCH_SIZE = 8

VALIDATION_SIZE = 0.20
RANDOM_STATE = 42

NUM_FRAMES = 16
OUTPUT_FPS = 8

CACHE_VERSION = 1

CACHE_SAVE_EVERY = 10


# ============================================================================
# Automatic UCF-Crime sequence discovery
# ============================================================================

_SEQUENCE_PATTERN = re.compile(
    r"^(Train|Test)/([^/]+)/(.+?)_(\d+)\.png$",
    re.IGNORECASE,
)


def _discover_sequences(
    zip_path: str,
) -> List[Dict[str, Any]]:
    """
    Discover source-video sequences directly from the frame ZIP.

    Example frame:
        Test/Abuse/Abuse028_x264_100.png

    Becomes:
        {
            "split": "Test",
            "category": "Abuse",
            "name": "Abuse028_x264",
            "prefix": "Test/Abuse/Abuse028_x264",
            "label": 1,
        }
    """

    print(
        "[CHEM][video_train] Scanning ZIP for video sequences..."
    )

    sequences = {}

    with zipfile.ZipFile(
        zip_path,
        "r",
    ) as z:

        for member in z.namelist():

            if not member.lower().endswith(".png"):
                continue

            match = _SEQUENCE_PATTERN.match(
                member
            )

            if not match:
                continue

            split = match.group(
                1
            )

            category = match.group(
                2
            )

            video_name = match.group(
                3
            )

            prefix = (
                f"{split}/{category}/{video_name}"
            )

            # UCF-Crime NormalVideos = label 0.
            # Every other category = anomaly label 1.
            label = (
                0
                if "normal" in category.lower()
                else 1
            )

            key = (
                split.lower(),
                category,
                video_name,
            )

            if key not in sequences:
                sequences[key] = {
                    "split": split,
                    "category": category,
                    "name": video_name,
                    "prefix": prefix,
                    "label": label,
                }

    samples = sorted(
        sequences.values(),
        key=lambda x: (
            x["split"],
            x["category"],
            x["name"],
        ),
    )

    if not samples:
        raise RuntimeError(
            "No UCF-Crime PNG video sequences were discovered."
        )

    print(
        f"[CHEM][video_train] "
        f"Discovered {len(samples)} unique video sequences."
    )

    counts = Counter()

    for sample in samples:
        split_name = sample["split"].lower()
        label_name = (
            "normal"
            if sample["label"] == 0
            else "anomaly"
        )

        counts[
            (
                split_name,
                label_name,
            )
        ] += 1

    print(
        "[CHEM][video_train] "
        f"Train normal={counts[('train', 'normal')]} "
        f"Train anomaly={counts[('train', 'anomaly')]} "
        f"Test normal={counts[('test', 'normal')]} "
        f"Test anomaly={counts[('test', 'anomaly')]}"
    )

    return samples


# ============================================================================
# Train / validation / test split
# ============================================================================

def _make_splits(
    samples: List[Dict[str, Any]],
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
]:

    train_pool = [
        s
        for s in samples
        if s["split"].lower() == "train"
    ]

    test_samples = [
        s
        for s in samples
        if s["split"].lower() == "test"
    ]

    if not train_pool:
        raise RuntimeError(
            "No Train sequences found."
        )

    if not test_samples:
        raise RuntimeError(
            "No Test sequences found."
        )

    labels = [
        int(s["label"])
        for s in train_pool
    ]

    train_samples, val_samples = train_test_split(
        train_pool,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    print()
    print(
        "[CHEM][video_train] ===== SPLITS ====="
    )

    for name, values in (
        ("TRAIN", train_samples),
        ("VAL", val_samples),
        ("TEST", test_samples),
    ):

        dist = Counter(
            int(x["label"])
            for x in values
        )

        print(
            f"[CHEM][video_train] "
            f"{name}: n={len(values)} "
            f"normal={dist[0]} "
            f"anomaly={dist[1]}"
        )

    # Explicit leakage guard.
    train_ids = {
        x["prefix"]
        for x in train_samples
    }

    val_ids = {
        x["prefix"]
        for x in val_samples
    }

    test_ids = {
        x["prefix"]
        for x in test_samples
    }

    if train_ids & val_ids:
        raise RuntimeError(
            "TRAIN/VAL video leakage detected."
        )

    if train_ids & test_ids:
        raise RuntimeError(
            "TRAIN/TEST video leakage detected."
        )

    if val_ids & test_ids:
        raise RuntimeError(
            "VAL/TEST video leakage detected."
        )

    print(
        "[CHEM][video_train] "
        "Video-level leakage check: PASSED"
    )

    return (
        train_samples,
        val_samples,
        test_samples,
    )


# ============================================================================
# ZIP frame utilities
# ============================================================================

def _frame_number(
    filename: str,
) -> int:

    base = os.path.basename(
        filename
    )

    match = re.search(
        r"_(\d+)\.png$",
        base,
        re.IGNORECASE,
    )

    if not match:
        return -1

    return int(
        match.group(1)
    )


def _get_sequence_frames(
    zip_file: zipfile.ZipFile,
    prefix: str,
) -> List[str]:

    names = [
        name
        for name in zip_file.namelist()
        if name.startswith(
            prefix + "_"
        )
        and name.lower().endswith(".png")
    ]

    names.sort(
        key=_frame_number
    )

    return names


def _sample_frame_names(
    names: List[str],
    count: int,
) -> List[str]:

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

    return [
        names[int(i)]
        for i in indices
    ]


def _read_sampled_frames(
    zip_file: zipfile.ZipFile,
    prefix: str,
) -> List[np.ndarray]:

    names = _get_sequence_frames(
        zip_file,
        prefix,
    )

    selected = _sample_frame_names(
        names,
        NUM_FRAMES,
    )

    if not selected:
        raise RuntimeError(
            f"No frames found for sequence {prefix}"
        )

    images = []

    for name in selected:

        raw = zip_file.read(
            name
        )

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

    return images


def _make_temporary_video(
    images: List[np.ndarray],
    temp_dir: str,
) -> str:

    height, width = images[0].shape[:2]

    video_path = os.path.join(
        temp_dir,
        "clip.avi",
    )

    writer = cv2.VideoWriter(
        video_path,
        cv2.VideoWriter_fourcc(
            *"MJPG"
        ),
        OUTPUT_FPS,
        (width, height),
    )

    if not writer.isOpened():
        raise RuntimeError(
            "Could not create temporary AVI."
        )

    for image in images:
        writer.write(
            image
        )

    writer.release()

    return video_path


# ============================================================================
# Cache helpers
# ============================================================================

def _cache_path(
    cache_dir: str,
    split_name: str,
) -> str:

    return os.path.join(
        cache_dir,
        f"{split_name}_video_ccg_v{CACHE_VERSION}.pt",
    )


def _save_cache(
    path: str,
    graphs: List[Any],
    processed: List[str],
    skipped: List[str],
) -> None:

    os.makedirs(
        os.path.dirname(path),
        exist_ok=True,
    )

    temporary = path + ".tmp"
    backup = path + ".bak"

    payload = {
        "cache_version": CACHE_VERSION,
        "graphs": graphs,
        "processed": processed,
        "skipped": skipped,
    }

    torch.save(
        payload,
        temporary,
    )

    # Windows can temporarily lock the existing cache file while another
    # process is reading it. Do not let a transient replace failure destroy
    # the entire preprocessing run. Keep the last valid cache untouched.
    for attempt in range(5):
        try:
            if os.path.exists(path):
                try:
                    os.replace(path, backup)
                except PermissionError:
                    pass

            os.replace(temporary, path)
            return

        except PermissionError as exc:
            if attempt == 4:
                print(
                    f"[CHEM][video_train] WARNING: cache replace failed "
                    f"after 5 attempts: {exc}. "
                    f"Keeping the existing cache; progress remains in {temporary}."
                )
                return

            import time
            time.sleep(1.0)

    return


def _load_cache(
    path: str,
):

    if not os.path.isfile(
        path
    ):
        return None

    try:

        payload = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

        if (
            not isinstance(
                payload,
                dict,
            )
        ):
            return None

        if (
            payload.get(
                "cache_version"
            )
            != CACHE_VERSION
        ):
            return None

        return payload

    except Exception as exc:

        print(
            f"[CHEM][video_train] "
            f"Could not load cache "
            f"{path}: {exc}"
        )

        return None


# ============================================================================
# Video -> CCG
# ============================================================================

def _build_video_graph_dataset(
    samples: List[Dict[str, Any]],
    zip_path: str,
    cache_path: str,
    video_encoder,
) -> List[Any]:

    cached = _load_cache(
        cache_path
    )

    if cached is None:

        graphs = []
        processed = set()
        skipped = set()

        print(
            f"[CHEM][video_train] "
            f"Starting fresh: {cache_path}"
        )

    else:

        graphs = cached.get(
            "graphs",
            [],
        )

        processed = {
            str(x)
            for x in cached.get(
                "processed",
                [],
            )
        }

        skipped = {
            str(x)
            for x in cached.get(
                "skipped",
                [],
            )
        }

        print(
            f"[CHEM][video_train] "
            f"Loaded cache: {cache_path} "
            f"graphs={len(graphs)} "
            f"processed={len(processed)} "
            f"skipped={len(skipped)}"
        )

    expected = {
        s["prefix"]
        for s in samples
    }

    with zipfile.ZipFile(
        zip_path,
        "r",
    ) as z:

        for index, sample in enumerate(
            samples,
            1,
        ):

            prefix = sample[
                "prefix"
            ]

            if (
                prefix in processed
                or prefix in skipped
            ):
                continue

            try:

                images = _read_sampled_frames(
                    z,
                    prefix,
                )

                with tempfile.TemporaryDirectory(
                    prefix="chem_video_train_"
                ) as temp_dir:

                    video_path = (
                        _make_temporary_video(
                            images,
                            temp_dir,
                        )
                    )

                    result = (
                        video_encoder.encode(
                            video_path,
                            num_frames=NUM_FRAMES,
                        )
                    )

                elements = list(
                    result.get(
                        "elements",
                        [],
                    )
                )

                if not elements:
                    raise RuntimeError(
                        "VideoEncoder returned zero elements."
                    )

                graph_result = build_graph(
                    elements,
                    int(sample["label"]),
                )

                graph = graph_result[
                    "data"
                ]

                graphs.append(
                    graph
                )

                processed.add(
                    prefix
                )

            except Exception as exc:

                print(
                    f"[CHEM][video_train] "
                    f"SKIP {prefix}: {exc}"
                )

                skipped.add(
                    prefix
                )

            handled = (
                len(processed)
                + len(skipped)
            )

            if (
                handled > 0
                and (
                    handled % CACHE_SAVE_EVERY == 0
                    or handled == len(samples)
                )
            ):

                _save_cache(
                    cache_path,
                    graphs,
                    sorted(
                        processed
                    ),
                    sorted(
                        skipped
                    ),
                )

                print(
                    f"[CHEM][video_train] "
                    f"Cache saved: "
                    f"{handled}/{len(samples)} "
                    f"graphs={len(graphs)}"
                )

            if (
                index % 10 == 0
                or index == len(samples)
            ):

                print(
                    f"[CHEM][video_train] "
                    f"{index}/{len(samples)} "
                    f"scanned | "
                    f"graphs={len(graphs)}"
                )

    covered = (
        processed
        | skipped
    )

    missing = (
        expected
        - covered
    )

    _save_cache(
        cache_path,
        graphs,
        sorted(
            processed
        ),
        sorted(
            skipped
        ),
    )

    if missing:
        raise RuntimeError(
            f"Incomplete cache {cache_path}: "
            f"{len(missing)} sequence(s) "
            f"were not handled."
        )

    print(
        f"[CHEM][video_train] "
        f"Dataset complete: "
        f"input={len(samples)} "
        f"graphs={len(graphs)} "
        f"processed={len(processed)} "
        f"skipped={len(skipped)}"
    )

    return graphs


# ============================================================================
# Training utilities
# ============================================================================

def _train_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
) -> float:

    model.train()

    total_loss = 0.0
    batches = 0

    for batch in loader:

        batch = batch.to(
            device
        )

        optimizer.zero_grad()

        log_probs = model(
            batch.x.float(),
            batch.edge_index,
            batch.batch,
        )

        target = batch.y.view(
            -1
        ).long()

        loss = criterion(
            log_probs,
            target,
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        total_loss += float(
            loss.item()
        )

        batches += 1

    return (
        total_loss
        / max(
            batches,
            1,
        )
    )


def _predict(
    model,
    loader,
    device,
):

    model.eval()

    probabilities = []
    labels = []

    total_loss = 0.0
    batches = 0

    criterion = nn.NLLLoss()

    with torch.no_grad():

        for batch in loader:

            batch = batch.to(
                device
            )

            output = model(
                batch.x.float(),
                batch.edge_index,
                batch.batch,
            )

            target = batch.y.view(
                -1
            ).long()

            loss = criterion(
                output,
                target,
            )

            total_loss += float(
                loss.item()
            )

            batches += 1

            prob = torch.exp(
                output
            )[:, 1]

            probabilities.extend(
                prob.cpu().tolist()
            )

            labels.extend(
                target.cpu().tolist()
            )

    return (
        labels,
        probabilities,
        total_loss / max(
            batches,
            1,
        ),
    )


def _metrics_at_threshold(
    labels: List[int],
    probabilities: List[float],
    threshold: float,
) -> Dict[str, float]:

    predictions = [
        1
        if p >= threshold
        else 0
        for p in probabilities
    ]

    return {
        "accuracy": float(
            accuracy_score(
                labels,
                predictions,
            )
        ),
        "precision": float(
            precision_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
    }


def _auc(
    labels: List[int],
    probabilities: List[float],
) -> float:

    if len(
        set(labels)
    ) < 2:
        return 0.0

    return float(
        roc_auc_score(
            labels,
            probabilities,
        )
    )


def _find_best_threshold(
    labels: List[int],
    probabilities: List[float],
) -> Tuple[
    float,
    Dict[str, float],
]:

    best_threshold = 0.5
    best_metrics = _metrics_at_threshold(
        labels,
        probabilities,
        best_threshold,
    )

    for i in range(
        5,
        96,
    ):

        threshold = i / 100.0

        metrics = _metrics_at_threshold(
            labels,
            probabilities,
            threshold,
        )

        if (
            metrics["f1"]
            > best_metrics["f1"]
        ):

            best_threshold = threshold
            best_metrics = metrics

    return (
        best_threshold,
        best_metrics,
    )


# ============================================================================
# Main training
# ============================================================================

def run_training(
    zip_path: str,
    cache_dir: str,
    epochs: int,
    batch_size: int,
) -> None:

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"[CHEM][video_train] Device: {device}"
    )

    # --------------------------------------------------------------------- #
    # Discover data
    # --------------------------------------------------------------------- #

    samples = _discover_sequences(
        zip_path
    )

    (
        train_samples,
        val_samples,
        test_samples,
    ) = _make_splits(
        samples
    )

    # --------------------------------------------------------------------- #
    # Load encoders once
    # --------------------------------------------------------------------- #

    print()
    print(
        "[CHEM][video_train] "
        "Loading ImageEncoder..."
    )

    from encoders.image_encoder import ImageEncoder
    from encoders.video_encoder import VideoEncoder

    image_encoder = ImageEncoder(
        device=str(
            device
        )
    )

    print(
        "[CHEM][video_train] "
        "Loading VideoEncoder..."
    )

    video_encoder = VideoEncoder(
        image_encoder=image_encoder,
        device=str(
            device
        ),
    )

    # --------------------------------------------------------------------- #
    # Cache paths
    # --------------------------------------------------------------------- #

    train_cache = _cache_path(
        cache_dir,
        "train",
    )

    val_cache = _cache_path(
        cache_dir,
        "val",
    )

    test_cache = _cache_path(
        cache_dir,
        "test",
    )

    # --------------------------------------------------------------------- #
    # Build/load graph datasets
    # --------------------------------------------------------------------- #

    print()
    print(
        "[CHEM][video_train] "
        "Preparing TRAIN graph cache..."
    )

    train_graphs = (
        _build_video_graph_dataset(
            train_samples,
            zip_path,
            train_cache,
            video_encoder,
        )
    )

    print()
    print(
        "[CHEM][video_train] "
        "Preparing VALIDATION graph cache..."
    )

    val_graphs = (
        _build_video_graph_dataset(
            val_samples,
            zip_path,
            val_cache,
            video_encoder,
        )
    )

    print()
    print(
        "[CHEM][video_train] "
        "Preparing TEST graph cache..."
    )

    test_graphs = (
        _build_video_graph_dataset(
            test_samples,
            zip_path,
            test_cache,
            video_encoder,
        )
    )

    print()
    print(
        "[CHEM][video_train] ===== GRAPH DATASETS ====="
    )

    print(
        f"[CHEM][video_train] "
        f"train_graphs={len(train_graphs)}"
    )

    print(
        f"[CHEM][video_train] "
        f"val_graphs={len(val_graphs)}"
    )

    print(
        f"[CHEM][video_train] "
        f"test_graphs={len(test_graphs)}"
    )

    # --------------------------------------------------------------------- #
    # Sanity checks
    # --------------------------------------------------------------------- #

    if not train_graphs:
        raise RuntimeError(
            "Training graph dataset is empty."
        )

    if not val_graphs:
        raise RuntimeError(
            "Validation graph dataset is empty."
        )

    if not test_graphs:
        raise RuntimeError(
            "Test graph dataset is empty."
        )

    # --------------------------------------------------------------------- #
    # DataLoaders
    # --------------------------------------------------------------------- #

    from torch_geometric.loader import DataLoader

    train_loader = DataLoader(
        train_graphs,
        batch_size=batch_size,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_graphs,
        batch_size=batch_size,
        shuffle=False,
    )

    test_loader = DataLoader(
        test_graphs,
        batch_size=batch_size,
        shuffle=False,
    )

    # --------------------------------------------------------------------- #
    # Model
    # --------------------------------------------------------------------- #

    print()
    print(
        "[CHEM][video_train] "
        "Initialising GAT..."
    )

    model = CHEMGraphAttentionNetwork(
        dropout=DROPOUT
    ).to(
        device
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    criterion = nn.NLLLoss()

    os.makedirs(
        CHECKPOINT_DIR,
        exist_ok=True,
    )

    # --------------------------------------------------------------------- #
    # Class distribution
    # --------------------------------------------------------------------- #

    train_labels = [
        int(g.y.view(-1)[0])
        for g in train_graphs
    ]

    val_labels = [
        int(g.y.view(-1)[0])
        for g in val_graphs
    ]

    test_labels = [
        int(g.y.view(-1)[0])
        for g in test_graphs
    ]

    print()
    print(
        "[CHEM][video_train] "
        "Graph label distributions:"
    )

    print(
        "TRAIN:",
        dict(
            Counter(
                train_labels
            )
        ),
    )

    print(
        "VAL:",
        dict(
            Counter(
                val_labels
            )
        ),
    )

    print(
        "TEST:",
        dict(
            Counter(
                test_labels
            )
        ),
    )

    # --------------------------------------------------------------------- #
    # Training loop
    # --------------------------------------------------------------------- #

    best_val_f1 = -1.0
    patience = 5
    epochs_without_improvement = 0

    print()
    print(
        "[CHEM][video_train] "
        "Starting video GAT training..."
    )

    for epoch in range(
        1,
        epochs + 1,
    ):

        train_loss = _train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
        )

        val_y, val_prob, val_loss = _predict(
            model,
            val_loader,
            device,
        )

        val_auc = _auc(
            val_y,
            val_prob,
        )

        val_threshold, val_metrics = (
            _find_best_threshold(
                val_y,
                val_prob,
            )
        )

        print(
            f"[CHEM][video_train] "
            f"epoch {epoch:3d}/{epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_auc={val_auc:.4f} | "
            f"val_f1={val_metrics['f1']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"threshold={val_threshold:.2f}"
        )

        if (
            val_metrics["f1"]
            > best_val_f1
        ):

            best_val_f1 = val_metrics[
                "f1"
            ]

            epochs_without_improvement = 0

            torch.save(
                {
                    "state_dict":
                        model.state_dict(),
                    "epoch":
                        epoch,
                    "val_f1":
                        best_val_f1,
                    "val_auc":
                        val_auc,
                    "threshold":
                        val_threshold,
                },
                BEST_CHECKPOINT,
            )

            print(
                "[CHEM][video_train] "
                f"New best checkpoint saved: "
                f"{BEST_CHECKPOINT}"
            )

        else:

            epochs_without_improvement += 1

            if (
                epochs_without_improvement
                >= patience
            ):

                print(
                    "[CHEM][video_train] "
                    f"Early stopping at epoch {epoch}."
                )

                break

    # --------------------------------------------------------------------- #
    # Load best checkpoint
    # --------------------------------------------------------------------- #

    if not os.path.isfile(
        BEST_CHECKPOINT
    ):

        raise RuntimeError(
            "Best checkpoint was not created."
        )

    checkpoint = torch.load(
        BEST_CHECKPOINT,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint[
            "state_dict"
        ]
    )

    best_threshold = float(
        checkpoint.get(
            "threshold",
            0.5,
        )
    )

    # --------------------------------------------------------------------- #
    # Validation report
    # --------------------------------------------------------------------- #

    val_y, val_prob, _ = _predict(
        model,
        val_loader,
        device,
    )

    val_metrics = _metrics_at_threshold(
        val_y,
        val_prob,
        best_threshold,
    )

    val_auc = _auc(
        val_y,
        val_prob,
    )

    # --------------------------------------------------------------------- #
    # FINAL TEST
    # --------------------------------------------------------------------- #

    test_y, test_prob, test_loss = _predict(
        model,
        test_loader,
        device,
    )

    test_metrics = _metrics_at_threshold(
        test_y,
        test_prob,
        best_threshold,
    )

    test_auc = _auc(
        test_y,
        test_prob,
    )

    print()
    print(
        "=" * 70
    )

    print(
        "CHEM VIDEO GAT FINAL RESULTS"
    )

    print(
        "=" * 70
    )

    print(
        f"Best epoch       : "
        f"{checkpoint.get('epoch')}"
    )

    print(
        f"Threshold        : "
        f"{best_threshold:.2f}"
    )

    print()
    print(
        "VALIDATION"
    )

    print(
        f"Accuracy         : "
        f"{val_metrics['accuracy']:.4f}"
    )

    print(
        f"Precision        : "
        f"{val_metrics['precision']:.4f}"
    )

    print(
        f"Recall           : "
        f"{val_metrics['recall']:.4f}"
    )

    print(
        f"F1               : "
        f"{val_metrics['f1']:.4f}"
    )

    print(
        f"AUROC            : "
        f"{val_auc:.4f}"
    )

    print()
    print(
        "FINAL TEST"
    )

    print(
        f"Accuracy         : "
        f"{test_metrics['accuracy']:.4f}"
    )

    print(
        f"Precision        : "
        f"{test_metrics['precision']:.4f}"
    )

    print(
        f"Recall           : "
        f"{test_metrics['recall']:.4f}"
    )

    print(
        f"F1               : "
        f"{test_metrics['f1']:.4f}"
    )

    print(
        f"AUROC            : "
        f"{test_auc:.4f}"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------------------- #
    # Save experiment summary
    # --------------------------------------------------------------------- #

    summary_path = os.path.join(
        CHECKPOINT_DIR,
        "video_baseline_results.json",
    )

    summary = {
        "dataset": "UCF-Crime",
        "train_sequences": len(
            train_samples
        ),
        "validation_sequences": len(
            val_samples
        ),
        "test_sequences": len(
            test_samples
        ),
        "train_graphs": len(
            train_graphs
        ),
        "validation_graphs": len(
            val_graphs
        ),
        "test_graphs": len(
            test_graphs
        ),
        "epochs_requested": epochs,
        "best_epoch": checkpoint.get(
            "epoch"
        ),
        "batch_size": batch_size,
        "learning_rate": LEARNING_RATE,
        "dropout": DROPOUT,
        "weight_decay": WEIGHT_DECAY,
        "threshold": best_threshold,
        "validation": {
            **val_metrics,
            "auc": val_auc,
        },
        "test": {
            **test_metrics,
            "auc": test_auc,
            "loss": test_loss,
        },
        "checkpoint": BEST_CHECKPOINT,
    }

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
        )

    print()
    print(
        "[CHEM][video_train] "
        f"Results saved to: {summary_path}"
    )


def main():

    parser = argparse.ArgumentParser(
        description=
        "Dynamic UCF-Crime CHEM video training."
    )

    parser.add_argument(
        "--zip_path",
        "--zip-path",
        dest="zip_path",
        default=ZIP_PATH_DEFAULT,
        help="UCF-Crime frame archive.",
    )

    parser.add_argument(
        "--cache_dir",
        "--cache-dir",
        dest="cache_dir",
        default=CACHE_DIR_DEFAULT,
        help="Video graph cache directory.",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
    )

    parser.add_argument(
        "--batch_size",
        "--batch-size",
        dest="batch_size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
    )

    args = parser.parse_args()

    run_training(
        zip_path=args.zip_path,
        cache_dir=args.cache_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()