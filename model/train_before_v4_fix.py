"""CHEM GAT training pipeline with resumable graph caching.

Current baseline:
    Hateful Memes -> Text + Image -> CCG -> GAT

Official splits:
    train              -> training
    dev_seen+unseen    -> validation
    test_seen+unseen   -> test

Important:
    Samples without a readable image are skipped. They are never silently
    converted into text-only graphs.

Graph caching:
    The expensive TextEncoder + ImageEncoder + graph-building stage is cached
    to disk so interrupted runs can resume and later GAT experiments do not
    recompute the encoders.
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Dict, List, Optional

import torch
from torch import nn

from model.gat_model import CHEMGraphAttentionNetwork


# --------------------------------------------------------------------------- #
# Paths / hyperparameters
# --------------------------------------------------------------------------- #

_CHECKPOINT_DIR = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "checkpoints")
)

_BEST_CHECKPOINT_PATH = os.path.join(
    _CHECKPOINT_DIR,
    "best_gat.pt",
)

_DEFAULT_CACHE_DIR = r"E:\policy-guard-data\chem_graph_cache"

_LEARNING_RATE = 0.001
_WEIGHT_DECAY = 5e-4
_EARLY_STOP_PATIENCE = 20

# Version 3 uses unique record keys instead of sample IDs.
_CACHE_VERSION = 3
_CACHE_SAVE_EVERY = 100


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #

def _load_samples(
    split: str,
    data_dir: Optional[str],
) -> List[Dict[str, Any]]:
    """Load raw Hateful Memes samples for one split."""

    try:
        from data.preprocess import hateful_memes
    except Exception as exc:
        print(
            f"[CHEM][train] WARNING: could not import "
            f"hateful_memes loader: {exc}"
        )
        return []

    loader = getattr(
        hateful_memes,
        "load_hateful_memes",
        None,
    )

    if loader is None:
        for name in (
            "load",
            "load_split",
            "iter_samples",
        ):
            loader = getattr(
                hateful_memes,
                name,
                None,
            )
            if loader is not None:
                break

    if loader is None:
        print(
            "[CHEM][train] ERROR: hateful_memes exposes "
            "no known loader."
        )
        return []

    try:
        try:
            samples = loader(
                data_dir,
                split,
            )
        except TypeError:
            samples = loader(split)

        return list(samples)

    except Exception as exc:
        print(
            f"[CHEM][train] WARNING: loader failed "
            f"for split={split!r}: {exc}"
        )
        return []


# --------------------------------------------------------------------------- #
# Cache helpers
# --------------------------------------------------------------------------- #

def _sample_key(
    index: int,
    sample: Dict[str, Any],
) -> str:
    """Return a unique key for one dataset record.

    The combined Hateful Memes dev split contains duplicate IDs across
    dev_seen and dev_unseen, so sample ID alone is not a safe cache key.
    """

    return f"{index}|{sample.get('img', '')}"


def _cache_path(
    cache_dir: str,
    split: str,
) -> str:
    """Return the cache path for one split."""

    return os.path.join(
        cache_dir,
        f"{split}_text_image_v{_CACHE_VERSION}.pt",
    )


def _save_cache(
    path: str,
    graphs: List[Any],
    processed_keys: List[str],
    skipped_keys: List[str],
) -> None:
    """Atomically save the current graph cache."""

    directory = os.path.dirname(path)

    os.makedirs(
        directory,
        exist_ok=True,
    )

    temp_path = path + ".tmp"

    payload = {
        "cache_version": _CACHE_VERSION,
        "graphs": graphs,
        "processed_keys": processed_keys,
        "skipped_keys": skipped_keys,
    }

    torch.save(
        payload,
        temp_path,
    )

    os.replace(
        temp_path,
        path,
    )


def _load_cache(
    path: str,
):
    """Load a graph cache if it exists."""

    if not os.path.isfile(path):
        return None

    try:
        payload = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

        if not isinstance(
            payload,
            dict,
        ):
            return None

        if payload.get(
            "cache_version"
        ) != _CACHE_VERSION:
            print(
                f"[CHEM][train] Cache version mismatch: "
                f"{path}"
            )
            return None

        graphs = payload.get(
            "graphs",
            [],
        )

        processed_keys = payload.get(
            "processed_keys",
            [],
        )

        skipped_keys = payload.get(
            "skipped_keys",
            [],
        )

        if not isinstance(
            graphs,
            list,
        ):
            return None

        if not isinstance(
            processed_keys,
            list,
        ):
            return None

        if not isinstance(
            skipped_keys,
            list,
        ):
            return None

        return {
            "graphs": graphs,
            "processed_keys": processed_keys,
            "skipped_keys": skipped_keys,
        }

    except Exception as exc:
        print(
            f"[CHEM][train] WARNING: could not load cache "
            f"{path}: {exc}"
        )
        return None


# --------------------------------------------------------------------------- #
# Graph construction + resumable caching
# --------------------------------------------------------------------------- #

def _build_dataset(
    data_dir: Optional[str],
    samples: List[Dict[str, Any]],
    text_encoder,
    image_encoder,
    cache_path: str,
) -> List[Any]:
    """Build complete text+image graphs with resumable caching."""

    from graph.graph_builder import build_graph
    from PIL import Image

    expected_keys = {
        _sample_key(
            i,
            sample,
        )
        for i, sample in enumerate(samples)
    }

    cached = _load_cache(
        cache_path
    )

    if cached is not None:
        dataset = cached["graphs"]

        processed_keys = {
            str(x)
            for x in cached["processed_keys"]
        }

        skipped_keys = {
            str(x)
            for x in cached["skipped_keys"]
        }

        print(
            f"[CHEM][train] Loaded cache: "
            f"{cache_path}"
        )

        print(
            f"[CHEM][train] Cached graphs={len(dataset)} "
            f"processed={len(processed_keys)} "
            f"skipped={len(skipped_keys)}"
        )

    else:
        dataset = []
        processed_keys = set()
        skipped_keys = set()

        print(
            f"[CHEM][train] No cache found for split; "
            f"starting from zero: {cache_path}"
        )

    total = len(samples)

    # ----------------------------------------------------------------------- #
    # Process samples
    # ----------------------------------------------------------------------- #

    for i, sample in enumerate(samples):

        sample_id = str(
            sample.get(
                "id",
                i,
            )
        )

        sample_key = _sample_key(
            i,
            sample,
        )

        # Already handled in a previous run.
        if (
            sample_key in processed_keys
            or sample_key in skipped_keys
        ):
            continue

        try:
            # ---------------------------------------------------------------- #
            # TEXT
            # ---------------------------------------------------------------- #

            text = sample.get(
                "text",
                "",
            ) or ""

            label = int(
                sample.get(
                    "label",
                    0,
                )
            )

            text_out = text_encoder.encode(
                text
            )

            elements = list(
                text_out.get(
                    "elements",
                    [],
                )
            )

            if not elements:
                print(
                    f"[CHEM][train] sample "
                    f"{sample_id}: no text elements; skipping."
                )

                skipped_keys.add(
                    sample_key
                )

                continue

            # ---------------------------------------------------------------- #
            # IMAGE
            # ---------------------------------------------------------------- #

            img_field = sample.get(
                "img"
            )

            if not img_field:
                print(
                    f"[CHEM][train] sample "
                    f"{sample_id}: missing image path; skipping."
                )

                skipped_keys.add(
                    sample_key
                )

                continue

            if isinstance(
                img_field,
                str,
            ):

                img_path = img_field

                if (
                    data_dir
                    and not os.path.isabs(
                        img_path
                    )
                ):
                    img_path = os.path.join(
                        data_dir,
                        img_path,
                    )

                if not os.path.isfile(
                    img_path
                ):
                    print(
                        f"[CHEM][train] sample "
                        f"{sample_id}: image not found; skipping."
                    )

                    skipped_keys.add(
                        sample_key
                    )

                    continue

                try:
                    with Image.open(
                        img_path
                    ) as pil_image:

                        image = pil_image.convert(
                            "RGB"
                        )

                except Exception as exc:

                    print(
                        f"[CHEM][train] sample "
                        f"{sample_id}: image open failed "
                        f"({exc}); skipping."
                    )

                    skipped_keys.add(
                        sample_key
                    )

                    continue

            else:

                try:
                    image = img_field.convert(
                        "RGB"
                    )

                except Exception as exc:

                    print(
                        f"[CHEM][train] sample "
                        f"{sample_id}: invalid image "
                        f"({exc}); skipping."
                    )

                    skipped_keys.add(
                        sample_key
                    )

                    continue

            # ---------------------------------------------------------------- #
            # IMAGE ENCODER
            # ---------------------------------------------------------------- #

            try:

                image_out = image_encoder.encode(
                    image
                )

            except Exception as exc:

                print(
                    f"[CHEM][train] sample "
                    f"{sample_id}: image encoding failed "
                    f"({exc}); skipping."
                )

                skipped_keys.add(
                    sample_key
                )

                continue

            image_elements = list(
                image_out.get(
                    "elements",
                    [],
                )
            )

            if not image_elements:

                print(
                    f"[CHEM][train] sample "
                    f"{sample_id}: image returned no elements; "
                    f"skipping."
                )

                skipped_keys.add(
                    sample_key
                )

                continue

            elements.extend(
                image_elements
            )

            # ---------------------------------------------------------------- #
            # CONTENT COMPOSITION GRAPH
            # ---------------------------------------------------------------- #

            graph_dict = build_graph(
                elements,
                label,
            )

            data = graph_dict[
                "data"
            ]

            dataset.append(
                data
            )

            processed_keys.add(
                sample_key
            )

        except Exception as exc:

            print(
                f"[CHEM][train] sample "
                f"{sample_id}: graph construction failed "
                f"({exc}); skipping."
            )

            skipped_keys.add(
                sample_key
            )

        # ------------------------------------------------------------------- #
        # Periodic checkpoint
        # ------------------------------------------------------------------- #

        handled = (
            len(processed_keys)
            + len(skipped_keys)
        )

        if (
            handled > 0
            and (
                handled % _CACHE_SAVE_EVERY == 0
                or handled == total
            )
        ):

            _save_cache(
                cache_path,
                dataset,
                sorted(
                    processed_keys
                ),
                sorted(
                    skipped_keys
                ),
            )

            print(
                f"[CHEM][train] Cache saved: "
                f"{handled}/{total} handled | "
                f"graphs={len(dataset)}"
            )

        if (
            (i + 1) % 100 == 0
            or (i + 1) == total
        ):

            print(
                f"[CHEM][train] scanned "
                f"{i + 1}/{total} samples | "
                f"graphs={len(dataset)}"
            )

    # ----------------------------------------------------------------------- #
    # Completeness check
    # ----------------------------------------------------------------------- #

    covered_keys = (
        processed_keys
        | skipped_keys
    )

    missing_keys = (
        expected_keys
        - covered_keys
    )

    # Always save the latest state before checking completeness.
    _save_cache(
        cache_path,
        dataset,
        sorted(
            processed_keys
        ),
        sorted(
            skipped_keys
        ),
    )

    if missing_keys:

        raise RuntimeError(
            f"[CHEM][train] Cache incomplete for "
            f"{cache_path}: "
            f"{len(missing_keys)} sample(s) "
            f"were not processed. "
            f"The partial cache was saved so the "
            f"next run can resume."
        )

    print(
        f"[CHEM][train] Dataset cache complete: "
        f"input={total}, "
        f"graphs={len(dataset)}, "
        f"processed={len(processed_keys)}, "
        f"skipped={len(skipped_keys)}"
    )

    return dataset


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def _compute_metrics(
    y_true: List[int],
    y_prob: List[float],
) -> Dict[str, float]:
    """Compute accuracy, precision, recall, F1 and AUC."""

    try:

        from evaluate.metrics import compute_metrics

        return compute_metrics(
            y_true,
            y_prob,
        )

    except Exception:

        pass

    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_pred = [
        1 if p >= 0.5 else 0
        for p in y_prob
    ]

    try:

        auc = (
            float(
                roc_auc_score(
                    y_true,
                    y_prob,
                )
            )
            if len(
                set(y_true)
            ) > 1
            else 0.0
        )

    except Exception:

        auc = 0.0

    return {
        "accuracy": float(
            accuracy_score(
                y_true,
                y_pred,
            )
        ),
        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "auc": auc,
    }


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #

def _evaluate(
    model,
    loader,
    device,
) -> Dict[str, Any]:
    """Evaluate the GAT."""

    model.eval()

    criterion = nn.NLLLoss()

    y_true: List[int] = []
    y_prob: List[float] = []

    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():

        for batch in loader:

            batch = batch.to(
                device
            )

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

            total_loss += float(
                loss.item()
            )

            n_batches += 1

            probs = torch.exp(
                log_probs
            )[:, 1]

            y_prob.extend(
                probs.cpu().tolist()
            )

            y_true.extend(
                target.cpu().tolist()
            )

    return {
        "metrics": _compute_metrics(
            y_true,
            y_prob,
        ),
        "loss": (
            total_loss
            / max(
                n_batches,
                1,
            )
        ),
    }


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #

def _train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
) -> float:
    """Train the GAT for one epoch."""

    model.train()

    total_loss = 0.0
    n_batches = 0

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

        optimizer.step()

        total_loss += float(
            loss.item()
        )

        n_batches += 1

    return (
        total_loss
        / max(
            n_batches,
            1,
        )
    )


def train(
    epochs: int = 30,
    batch_size: int = 32,
    data_dir: Optional[str] = None,
    cache_dir: str = _DEFAULT_CACHE_DIR,
    wandb_project: str = "chem",
) -> Optional[str]:
    """Train CHEM GAT using cached graph datasets."""

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"[CHEM][train] Using device: {device}"
    )

    wandb = _init_wandb(
        project=wandb_project,
        epochs=epochs,
        batch_size=batch_size,
        cache_dir=cache_dir,
    )

    # ----------------------------------------------------------------------- #
    # Encoders
    # ----------------------------------------------------------------------- #

    from encoders.text_encoder import TextEncoder
    from encoders.image_encoder import ImageEncoder

    print(
        "[CHEM][train] Loading text + image encoders ..."
    )

    text_encoder = TextEncoder(
        device=str(
            device
        )
    )

    image_encoder = ImageEncoder(
        device=str(
            device
        )
    )

    # ----------------------------------------------------------------------- #
    # Official splits
    # ----------------------------------------------------------------------- #

    train_samples = _load_samples(
        "train",
        data_dir,
    )

    dev_samples = _load_samples(
        "dev",
        data_dir,
    )

    test_samples = _load_samples(
        "test",
        data_dir,
    )

    print(
        "[CHEM][train] Raw samples -> "
        f"train={len(train_samples)} "
        f"dev={len(dev_samples)} "
        f"test={len(test_samples)}"
    )

    if (
        not train_samples
        or not dev_samples
        or not test_samples
    ):

        print(
            "[CHEM][train] ERROR: one or more "
            "official splits are empty."
        )

        _wandb_finish(
            wandb
        )

        return None

    # ----------------------------------------------------------------------- #
    # Cache paths
    # ----------------------------------------------------------------------- #

    train_cache = _cache_path(
        cache_dir,
        "train",
    )

    dev_cache = _cache_path(
        cache_dir,
        "dev",
    )

    test_cache = _cache_path(
        cache_dir,
        "test",
    )

    # ----------------------------------------------------------------------- #
    # Build/load graph caches
    # ----------------------------------------------------------------------- #

    print(
        "[CHEM][train] Preparing training graphs ..."
    )

    train_dataset = _build_dataset(
        data_dir,
        train_samples,
        text_encoder,
        image_encoder,
        train_cache,
    )

    print(
        "[CHEM][train] Preparing validation graphs ..."
    )

    val_dataset = _build_dataset(
        data_dir,
        dev_samples,
        text_encoder,
        image_encoder,
        dev_cache,
    )

    print(
        "[CHEM][train] Preparing test graphs ..."
    )

    test_dataset = _build_dataset(
        data_dir,
        test_samples,
        text_encoder,
        image_encoder,
        test_cache,
    )

    print(
        "[CHEM][train] Graphs -> "
        f"train={len(train_dataset)} "
        f"val={len(val_dataset)} "
        f"test={len(test_dataset)}"
    )

    # Safety check: these are the only expected graph counts for the
    # current dataset state.
    expected_train_graphs = len(train_samples)
    expected_val_graphs = (
        len(dev_samples) - 26
    )
    expected_test_graphs = (
        len(test_samples) - 407
    )

    if len(train_dataset) != expected_train_graphs:
        raise RuntimeError(
            f"[CHEM][train] Unexpected train graph count: "
            f"expected {expected_train_graphs}, "
            f"got {len(train_dataset)}."
        )

    if len(val_dataset) != expected_val_graphs:
        raise RuntimeError(
            f"[CHEM][train] Unexpected validation graph count: "
            f"expected {expected_val_graphs}, "
            f"got {len(val_dataset)}."
        )

    if len(test_dataset) != expected_test_graphs:
        raise RuntimeError(
            f"[CHEM][train] Unexpected test graph count: "
            f"expected {expected_test_graphs}, "
            f"got {len(test_dataset)}."
        )

    # ----------------------------------------------------------------------- #
    # DataLoaders
    # ----------------------------------------------------------------------- #

    from torch_geometric.loader import DataLoader

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    # ----------------------------------------------------------------------- #
    # Model
    # ----------------------------------------------------------------------- #

    model = CHEMGraphAttentionNetwork(
        dropout=0.3
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=_LEARNING_RATE,
        weight_decay=_WEIGHT_DECAY,
    )

    criterion = nn.NLLLoss()

    os.makedirs(
        _CHECKPOINT_DIR,
        exist_ok=True,
    )

    # ----------------------------------------------------------------------- #
    # Training loop
    # ----------------------------------------------------------------------- #

    best_val_f1 = -1.0
    epochs_without_improvement = 0

    print(
        "[CHEM][train] Starting GAT training ..."
    )

    for epoch in range(
        1,
        epochs + 1,
    ):

        train_loss = _train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
        )

        val_eval = _evaluate(
            model,
            val_loader,
            device,
        )

        val_metrics = val_eval[
            "metrics"
        ]

        val_f1 = val_metrics.get(
            "f1",
            0.0,
        )

        print(
            f"[CHEM][train] epoch "
            f"{epoch:3d}/{epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_eval['loss']:.4f} | "
            f"val_f1={val_f1:.4f} | "
            f"val_acc="
            f"{val_metrics.get('accuracy', 0.0):.4f}"
        )

        _wandb_log(
            wandb,
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_eval[
                    "loss"
                ],
                **{
                    f"val_{k}": v
                    for k, v in val_metrics.items()
                },
            },
        )

        if val_f1 > best_val_f1:

            best_val_f1 = val_f1
            epochs_without_improvement = 0

            torch.save(
                {
                    "state_dict":
                        model.state_dict(),
                    "val_f1":
                        best_val_f1,
                    "epoch":
                        epoch,
                },
                _BEST_CHECKPOINT_PATH,
            )

            print(
                f"[CHEM][train] new best "
                f"val_f1={best_val_f1:.4f}; "
                f"saved -> {_BEST_CHECKPOINT_PATH}"
            )

        else:

            epochs_without_improvement += 1

            if (
                epochs_without_improvement
                >= _EARLY_STOP_PATIENCE
            ):

                print(
                    f"[CHEM][train] early stopping "
                    f"at epoch {epoch}"
                )

                break

    # ----------------------------------------------------------------------- #
    # Final test
    # ----------------------------------------------------------------------- #

    print(
        "[CHEM][train] Loading best checkpoint ..."
    )

    if not os.path.isfile(
        _BEST_CHECKPOINT_PATH
    ):

        print(
            "[CHEM][train] ERROR: no best checkpoint found."
        )

        _wandb_finish(
            wandb
        )

        return None

    checkpoint = torch.load(
        _BEST_CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint[
            "state_dict"
        ]
    )

    test_eval = _evaluate(
        model,
        test_loader,
        device,
    )

    test_metrics = test_eval[
        "metrics"
    ]

    print(
        "[CHEM][train] ===== TEST METRICS ====="
    )

    for key in (
        "accuracy",
        "precision",
        "recall",
        "f1",
        "auc",
    ):

        print(
            f"[CHEM][train] "
            f"{key:9s}: "
            f"{test_metrics.get(key, 0.0):.4f}"
        )

    _wandb_log(
        wandb,
        {
            f"test_{k}": v
            for k, v in test_metrics.items()
        },
    )

    _wandb_finish(
        wandb
    )

    return _BEST_CHECKPOINT_PATH


# --------------------------------------------------------------------------- #
# W&B helpers
# --------------------------------------------------------------------------- #

def _init_wandb(
    project: str,
    epochs: int,
    batch_size: int,
    cache_dir: str,
):
    """Initialise W&B safely."""

    try:

        import wandb

        mode = os.environ.get(
            "WANDB_MODE",
            "online",
        )

        wandb.init(
            project=project,
            mode=mode,
            config={
                "epochs":
                    epochs,
                "batch_size":
                    batch_size,
                "lr":
                    _LEARNING_RATE,
                "weight_decay":
                    _WEIGHT_DECAY,
                "early_stop_patience":
                    _EARLY_STOP_PATIENCE,
                "architecture":
                    "GAT(768->256x8->2)",
                "dataset_split":
                    "official_train_dev_test",
                "image_policy":
                    "skip_missing_or_invalid",
                "graph_cache":
                    cache_dir,
            },
        )

        print(
            f"[CHEM][train] "
            f"W&B initialised "
            f"(mode={mode})."
        )

        return wandb

    except Exception as exc:

        print(
            f"[CHEM][train] W&B unavailable "
            f"({exc}); continuing without logging."
        )

        return None


def _wandb_log(
    wandb,
    payload: Dict[str, Any],
) -> None:
    """Log to W&B if available."""

    if wandb is None:
        return

    try:
        wandb.log(
            payload
        )
    except Exception:
        pass


def _wandb_finish(
    wandb,
) -> None:
    """Finish W&B if active."""

    if wandb is None:
        return

    try:
        wandb.finish()
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=
        "Train the CHEM GAT harm classifier."
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Maximum epochs.",
    )

    parser.add_argument(
        "--batch_size",
        "--batch-size",
        dest="batch_size",
        type=int,
        default=32,
        help="Graphs per batch.",
    )

    parser.add_argument(
        "--data_dir",
        "--data-dir",
        dest="data_dir",
        type=str,
        default=None,
        help="Hateful Memes dataset root.",
    )

    parser.add_argument(
        "--cache_dir",
        "--cache-dir",
        dest="cache_dir",
        type=str,
        default=_DEFAULT_CACHE_DIR,
        help="Directory for resumable graph caches.",
    )

    parser.add_argument(
        "--wandb_project",
        "--wandb-project",
        dest="wandb_project",
        type=str,
        default="chem",
        help="W&B project name.",
    )

    args = parser.parse_args()

    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        wandb_project=args.wandb_project,
    )


if __name__ == "__main__":
    main()