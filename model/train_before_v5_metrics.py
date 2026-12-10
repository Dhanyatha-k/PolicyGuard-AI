
"""CHEM GAT training pipeline with safe, resumable graph caching.

Pipeline:
    Hateful Memes -> Text + Image -> CCG -> GAT

Training:
    Official train split -> model training
    Official dev split   -> validation and checkpoint selection
    Official test split  -> not used for supervised metrics (unlabeled)

Cache version 4:
    Uses a fingerprint of index, ID, image, text and label.
    Uses a separate cache directory from previous experiments.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from typing import Any, Dict, List, Optional

import torch
from torch import nn

from model.gat_model import CHEMGraphAttentionNetwork


# --------------------------------------------------------------------------- #
# Paths and hyperparameters
# --------------------------------------------------------------------------- #

_CHECKPOINT_DIR = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "checkpoints")
)

_BEST_CHECKPOINT_PATH = os.path.join(
    _CHECKPOINT_DIR,
    "best_gat_v4.pt",
)

_DEFAULT_CACHE_DIR = r"E:\policy-guard-data\chem_graph_cache_v4"

_LEARNING_RATE = 0.001
_WEIGHT_DECAY = 5e-4
_EARLY_STOP_PATIENCE = 20

_CACHE_VERSION = 4
_CACHE_SAVE_EVERY = 100


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #

def _load_samples(
    split: str,
    data_dir: Optional[str],
) -> List[Dict[str, Any]]:
    """Load raw Hateful Memes samples."""

    try:
        from data.preprocess import hateful_memes

        loader = getattr(
            hateful_memes,
            "load_hateful_memes",
            None,
        )

        if loader is None:
            raise ImportError(
                "load_hateful_memes function not found."
            )

        samples = loader(data_dir, split)

        return list(samples)

    except Exception as exc:
        print(
            f"[CHEM][train] ERROR loading {split}: {exc}"
        )
        return []


# --------------------------------------------------------------------------- #
# Cache helpers
# --------------------------------------------------------------------------- #

def _sample_key(
    index: int,
    sample: Dict[str, Any],
) -> str:
    """Fingerprint all fields that affect graph construction."""

    payload = {
        "index": index,
        "id": str(sample.get("id", "")),
        "img": str(sample.get("img", "")),
        "text": str(sample.get("text", "")),
        "label": int(sample.get("label", -1)),
    }

    encoded = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def _cache_path(
    cache_dir: str,
    split: str,
) -> str:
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
    """Atomically save graph cache."""

    os.makedirs(
        os.path.dirname(path),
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


def _load_cache(path: str):
    """Load a valid cache."""

    if not os.path.isfile(path):
        return None

    try:
        payload = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

        if not isinstance(payload, dict):
            return None

        if payload.get("cache_version") != _CACHE_VERSION:
            return None

        graphs = payload.get("graphs", [])
        processed = payload.get("processed_keys", [])
        skipped = payload.get("skipped_keys", [])

        if not all(
            isinstance(value, list)
            for value in (graphs, processed, skipped)
        ):
            return None

        return {
            "graphs": graphs,
            "processed_keys": processed,
            "skipped_keys": skipped,
        }

    except Exception as exc:
        print(
            f"[CHEM][train] Cache load warning: {exc}"
        )
        return None


# --------------------------------------------------------------------------- #
# Graph construction
# --------------------------------------------------------------------------- #

def _build_dataset(
    data_dir: Optional[str],
    samples: List[Dict[str, Any]],
    text_encoder,
    image_encoder,
    cache_path: str,
) -> List[Any]:
    """Build labelled text-image graphs with resumable caching."""

    from graph.graph_builder import build_graph
    from PIL import Image

    # Reject missing or unlabeled records in supervised datasets.
    invalid_indices = [
        i
        for i, sample in enumerate(samples)
        if int(sample.get("label", -1)) not in (0, 1)
    ]

    if invalid_indices:
        raise ValueError(
            f"Supervised dataset contains {len(invalid_indices)} "
            f"invalid labels. First indices: {invalid_indices[:10]}"
        )

    expected_keys = {
        _sample_key(i, sample)
        for i, sample in enumerate(samples)
    }

    cached = _load_cache(cache_path)

    if cached is not None:
        old_processed = set(
            str(x) for x in cached["processed_keys"]
        )

        old_skipped = set(
            str(x) for x in cached["skipped_keys"]
        )

        old_covered = old_processed | old_skipped

        # Never mix graphs from a different dataset state.
        cache_is_valid = (
            old_covered.issubset(expected_keys)
            and len(cached["graphs"]) == len(old_processed)
        )

        if cache_is_valid:
            dataset = cached["graphs"]
            processed_keys = old_processed
            skipped_keys = old_skipped

            print(
                f"[CHEM][train] Loaded cache: {cache_path}"
            )
        else:
            print(
                "[CHEM][train] Cache does not match current dataset. "
                "Starting a fresh cache."
            )

            dataset = []
            processed_keys = set()
            skipped_keys = set()

    else:
        dataset = []
        processed_keys = set()
        skipped_keys = set()

        print(
            f"[CHEM][train] Starting new cache: {cache_path}"
        )

    total = len(samples)

    for i, sample in enumerate(samples):

        sample_id = str(sample.get("id", i))
        sample_key = _sample_key(i, sample)

        if (
            sample_key in processed_keys
            or sample_key in skipped_keys
        ):
            continue

        try:
            # --------------------------------------------------------------- #
            # LABEL
            # --------------------------------------------------------------- #

            label = int(sample["label"])

            if label not in (0, 1):
                raise ValueError(
                    f"Invalid label {label}"
                )

            # --------------------------------------------------------------- #
            # TEXT ENCODING
            # --------------------------------------------------------------- #

            text = sample.get("text", "") or ""

            text_out = text_encoder.encode(text)

            elements = list(
                text_out.get("elements", [])
            )

            if not elements:
                print(
                    f"[CHEM][train] {sample_id}: "
                    "no text elements; skipping."
                )

                skipped_keys.add(sample_key)
                continue

            # --------------------------------------------------------------- #
            # IMAGE LOADING
            # --------------------------------------------------------------- #

            img_field = sample.get("img")

            if not img_field:
                print(
                    f"[CHEM][train] {sample_id}: "
                    "missing image path; skipping."
                )

                skipped_keys.add(sample_key)
                continue

            if isinstance(img_field, str):

                img_path = img_field

                if (
                    data_dir
                    and not os.path.isabs(img_path)
                ):
                    img_path = os.path.join(
                        data_dir,
                        img_path,
                    )

                if not os.path.isfile(img_path):
                    print(
                        f"[CHEM][train] {sample_id}: "
                        f"image not found: {img_path}"
                    )

                    skipped_keys.add(sample_key)
                    continue

                try:
                    with Image.open(img_path) as pil_image:
                        image = pil_image.convert("RGB")

                except Exception as exc:
                    print(
                        f"[CHEM][train] {sample_id}: "
                        f"image open failed: {exc}"
                    )

                    skipped_keys.add(sample_key)
                    continue

            else:
                try:
                    image = img_field.convert("RGB")

                except Exception as exc:
                    print(
                        f"[CHEM][train] {sample_id}: "
                        f"invalid image: {exc}"
                    )

                    skipped_keys.add(sample_key)
                    continue

            # --------------------------------------------------------------- #
            # IMAGE ENCODING
            # --------------------------------------------------------------- #

            try:
                image_out = image_encoder.encode(image)

            except Exception as exc:
                print(
                    f"[CHEM][train] {sample_id}: "
                    f"image encoding failed: {exc}"
                )

                skipped_keys.add(sample_key)
                continue

            image_elements = list(
                image_out.get("elements", [])
            )

            if not image_elements:
                print(
                    f"[CHEM][train] {sample_id}: "
                    "no image elements; skipping."
                )

                skipped_keys.add(sample_key)
                continue

            elements.extend(image_elements)

            # --------------------------------------------------------------- #
            # GRAPH CONSTRUCTION
            # --------------------------------------------------------------- #

            graph_dict = build_graph(
                elements,
                label,
            )

            graph_data = graph_dict["data"]

            dataset.append(graph_data)
            processed_keys.add(sample_key)

        except Exception as exc:
            print(
                f"[CHEM][train] {sample_id}: "
                f"graph construction failed: {exc}"
            )

            skipped_keys.add(sample_key)

        # --------------------------------------------------------------- #
        # PERIODIC CACHE SAVE
        # --------------------------------------------------------------- #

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
                sorted(processed_keys),
                sorted(skipped_keys),
            )

            print(
                f"[CHEM][train] Cache saved: "
                f"{handled}/{total} | "
                f"graphs={len(dataset)}"
            )

        if (
            (i + 1) % 100 == 0
            or (i + 1) == total
        ):
            print(
                f"[CHEM][train] Scanned "
                f"{i + 1}/{total} | "
                f"graphs={len(dataset)}"
            )

    # ----------------------------------------------------------------------- #
    # Completeness check
    # ----------------------------------------------------------------------- #

    covered_keys = processed_keys | skipped_keys
    missing_keys = expected_keys - covered_keys

    _save_cache(
        cache_path,
        dataset,
        sorted(processed_keys),
        sorted(skipped_keys),
    )

    if missing_keys:
        raise RuntimeError(
            f"Cache incomplete: {len(missing_keys)} samples "
            "were not processed."
        )

    print(
        f"[CHEM][train] Dataset complete: "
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
    """Compute binary classification metrics."""

    if not y_true:
        raise ValueError(
            "Cannot calculate metrics: no labelled samples."
        )

    if len(y_true) != len(y_prob):
        raise ValueError(
            "Prediction and target lengths do not match."
        )

    if any(label not in (0, 1) for label in y_true):
        raise ValueError(
            "Metrics received labels other than 0 and 1."
        )

    from evaluate.metrics import compute_metrics

    return compute_metrics(
        y_true,
        y_prob,
    )


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #

def _evaluate(
    model,
    loader,
    device,
) -> Dict[str, Any]:
    """Evaluate only on labelled validation data."""

    model.eval()

    criterion = nn.NLLLoss()

    y_true: List[int] = []
    y_prob: List[float] = []

    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():

        for batch in loader:

            batch = batch.to(device)

            log_probs = model(
                batch.x.float(),
                batch.edge_index,
                batch.batch,
            )

            target = batch.y.view(-1).long()

            if torch.any(
                (target < 0) | (target > 1)
            ):
                raise ValueError(
                    "Unlabeled or invalid targets found in evaluation."
                )

            loss = criterion(
                log_probs,
                target,
            )

            total_loss += float(loss.item())
            n_batches += 1

            probabilities = torch.exp(log_probs)[:, 1]

            y_prob.extend(
                probabilities.cpu().tolist()
            )

            y_true.extend(
                target.cpu().tolist()
            )

    if not y_true:
        raise ValueError(
            "Validation loader produced no labelled samples."
        )

    return {
        "metrics": _compute_metrics(y_true, y_prob),
        "loss": total_loss / max(n_batches, 1),
    }


# --------------------------------------------------------------------------- #
# Training epoch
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

        batch = batch.to(device)

        target = batch.y.view(-1).long()

        if torch.any(
            (target < 0) | (target > 1)
        ):
            raise ValueError(
                "Invalid training labels detected."
            )

        optimizer.zero_grad()

        log_probs = model(
            batch.x.float(),
            batch.edge_index,
            batch.batch,
        )

        loss = criterion(
            log_probs,
            target,
        )

        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())
        n_batches += 1

    if n_batches == 0:
        raise ValueError(
            "Training loader produced no batches."
        )

    return total_loss / n_batches


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #

def train(
    epochs: int = 30,
    batch_size: int = 16,
    data_dir: Optional[str] = None,
    cache_dir: str = _DEFAULT_CACHE_DIR,
    wandb_project: str = "chem",
) -> Optional[str]:
    """Train CHEM GAT using official train and dev splits."""

    if epochs <= 0 or batch_size <= 0:
        raise ValueError(
            "epochs and batch_size must be positive."
        )

    if not data_dir:
        raise ValueError(
            "Please provide the Hateful Memes data directory "
            "using --data_dir."
        )

    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(
        f"[CHEM][train] Device: {device}"
    )

    print(
        f"[CHEM][train] Cache directory: {cache_dir}"
    )

    print(
        f"[CHEM][train] Checkpoint: {_BEST_CHECKPOINT_PATH}"
    )

    wandb = _init_wandb(
        project=wandb_project,
        epochs=epochs,
        batch_size=batch_size,
        cache_dir=cache_dir,
    )

    try:
        # --------------------------------------------------------------- #
        # Load encoders
        # --------------------------------------------------------------- #

        from encoders.text_encoder import TextEncoder
        from encoders.image_encoder import ImageEncoder

        print(
            "[CHEM][train] Loading text and image encoders ..."
        )

        text_encoder = TextEncoder(
            device=str(device)
        )

        image_encoder = ImageEncoder(
            device=str(device)
        )

        # --------------------------------------------------------------- #
        # Load labelled official splits
        # --------------------------------------------------------------- #

        train_samples = _load_samples(
            "train",
            data_dir,
        )

        dev_samples = _load_samples(
            "dev",
            data_dir,
        )

        print(
            "[CHEM][train] Raw labelled samples -> "
            f"train={len(train_samples)}, "
            f"dev={len(dev_samples)}"
        )

        if not train_samples or not dev_samples:
            raise RuntimeError(
                "Training or validation split is empty."
            )

        # Verify labels before expensive encoding.
        for split_name, samples in (
            ("train", train_samples),
            ("dev", dev_samples),
        ):
            labels = [
                int(sample.get("label", -1))
                for sample in samples
            ]

            invalid_count = sum(
                label not in (0, 1)
                for label in labels
            )

            if invalid_count:
                raise ValueError(
                    f"{split_name} contains {invalid_count} "
                    "unlabeled or invalid samples."
                )

            print(
                f"[CHEM][train] {split_name} raw labels -> "
                f"safe={labels.count(0)}, "
                f"harmful={labels.count(1)}"
            )

        # --------------------------------------------------------------- #
        # Build/load graph caches
        # --------------------------------------------------------------- #

        os.makedirs(
            cache_dir,
            exist_ok=True,
        )

        train_dataset = _build_dataset(
            data_dir,
            train_samples,
            text_encoder,
            image_encoder,
            _cache_path(cache_dir, "train"),
        )

        val_dataset = _build_dataset(
            data_dir,
            dev_samples,
            text_encoder,
            image_encoder,
            _cache_path(cache_dir, "dev"),
        )

        print(
            "[CHEM][train] Graph totals -> "
            f"train={len(train_dataset)}, "
            f"validation={len(val_dataset)}"
        )

        if not train_dataset or not val_dataset:
            raise RuntimeError(
                "Training or validation graph dataset is empty."
            )

        # --------------------------------------------------------------- #
        # Graph label distribution
        # --------------------------------------------------------------- #

        for split_name, dataset in (
            ("train", train_dataset),
            ("validation", val_dataset),
        ):
            graph_labels = [
                int(graph.y.reshape(-1)[0].item())
                for graph in dataset
            ]

            print(
                f"[CHEM][train] {split_name} graph labels -> "
                f"safe={graph_labels.count(0)}, "
                f"harmful={graph_labels.count(1)}"
            )

        # --------------------------------------------------------------- #
        # DataLoaders
        # --------------------------------------------------------------- #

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

        # --------------------------------------------------------------- #
        # Model and optimizer
        # --------------------------------------------------------------- #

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

        # --------------------------------------------------------------- #
        # Training loop
        # --------------------------------------------------------------- #

        best_val_f1 = -1.0
        epochs_without_improvement = 0

        print(
            "[CHEM][train] Starting GAT training ..."
        )

        for epoch in range(1, epochs + 1):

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

            val_metrics = val_eval["metrics"]
            val_f1 = val_metrics["f1"]

            print(
                f"[CHEM][train] Epoch "
                f"{epoch:02d}/{epochs} | "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={val_eval['loss']:.4f} | "
                f"val_accuracy={val_metrics['accuracy']:.4f} | "
                f"val_precision={val_metrics['precision']:.4f} | "
                f"val_recall={val_metrics['recall']:.4f} | "
                f"val_f1={val_f1:.4f} | "
                f"val_auc={val_metrics['auc']:.4f}"
            )

            _wandb_log(
                wandb,
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_eval["loss"],
                    **{
                        f"val_{key}": value
                        for key, value in val_metrics.items()
                    },
                },
            )

            if val_f1 > best_val_f1:

                best_val_f1 = val_f1
                epochs_without_improvement = 0

                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "val_f1": best_val_f1,
                        "epoch": epoch,
                        "cache_version": _CACHE_VERSION,
                    },
                    _BEST_CHECKPOINT_PATH,
                )

                print(
                    f"[CHEM][train] New best validation F1: "
                    f"{best_val_f1:.4f}"
                )

                print(
                    f"[CHEM][train] Saved checkpoint: "
                    f"{_BEST_CHECKPOINT_PATH}"
                )

            else:
                epochs_without_improvement += 1

                if (
                    epochs_without_improvement
                    >= _EARLY_STOP_PATIENCE
                ):
                    print(
                        f"[CHEM][train] Early stopping at epoch {epoch}."
                    )
                    break

        # --------------------------------------------------------------- #
        # Reload best checkpoint
        # --------------------------------------------------------------- #

        if not os.path.isfile(_BEST_CHECKPOINT_PATH):
            raise RuntimeError(
                "Training completed without producing a checkpoint."
            )

        checkpoint = torch.load(
            _BEST_CHECKPOINT_PATH,
            map_location=device,
            weights_only=False,
        )

        model.load_state_dict(
            checkpoint["state_dict"]
        )

        # --------------------------------------------------------------- #
        # Final validation metrics
        # --------------------------------------------------------------- #

        final_eval = _evaluate(
            model,
            val_loader,
            device,
        )

        final_metrics = final_eval["metrics"]

        print(
            "\n[CHEM][train] ===== FINAL VALIDATION METRICS ====="
        )

        for key in (
            "accuracy",
            "precision",
            "recall",
            "f1",
            "auc",
        ):
            print(
                f"[CHEM][train] {key:9s}: "
                f"{final_metrics[key]:.4f}"
            )

        print(
            "\n[CHEM][train] Official test metrics were not calculated."
        )

        print(
            "[CHEM][train] The official test split has no ground-truth labels."
        )

        _wandb_log(
            wandb,
            {
                f"final_val_{key}": value
                for key, value in final_metrics.items()
            },
        )

        print(
            f"\n[CHEM][train] Best checkpoint: "
            f"{_BEST_CHECKPOINT_PATH}"
        )

        return _BEST_CHECKPOINT_PATH

    finally:
        _wandb_finish(wandb)


# --------------------------------------------------------------------------- #
# W&B helpers
# --------------------------------------------------------------------------- #

def _init_wandb(
    project: str,
    epochs: int,
    batch_size: int,
    cache_dir: str,
):
    """Initialize W&B safely."""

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
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": _LEARNING_RATE,
                "weight_decay": _WEIGHT_DECAY,
                "early_stop_patience": _EARLY_STOP_PATIENCE,
                "architecture": "GAT(768->256x8->2)",
                "dataset_split": "official_train_dev",
                "image_policy": "skip_missing_or_invalid",
                "graph_cache": cache_dir,
                "cache_version": _CACHE_VERSION,
            },
        )

        print(
            f"[CHEM][train] W&B initialized (mode={mode})."
        )

        return wandb

    except Exception as exc:
        print(
            f"[CHEM][train] W&B unavailable: {exc}"
        )

        return None


def _wandb_log(
    wandb,
    payload: Dict[str, Any],
) -> None:
    if wandb is None:
        return

    try:
        wandb.log(payload)
    except Exception:
        pass


def _wandb_finish(wandb) -> None:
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
    parser = argparse.ArgumentParser(
        description="Train the CHEM GAT harm classifier."
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--batch_size",
        "--batch-size",
        dest="batch_size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--data_dir",
        "--data-dir",
        dest="data_dir",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--cache_dir",
        "--cache-dir",
        dest="cache_dir",
        type=str,
        default=_DEFAULT_CACHE_DIR,
    )

    parser.add_argument(
        "--wandb_project",
        "--wandb-project",
        dest="wandb_project",
        type=str,
        default="chem",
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
