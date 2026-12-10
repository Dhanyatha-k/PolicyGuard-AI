"""CHEM GAT training pipeline (Facebook Hateful Memes).

This is the text + image baseline training pipeline for CHEM.

Dataset handling:
    train              -> training
    dev_seen + unseen  -> validation
    test_seen + unseen -> final test

For this baseline, a sample is used only when both text and image
can be successfully encoded. Missing/corrupt images are skipped
rather than silently converting the sample to text-only.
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

_LEARNING_RATE = 0.005
_WEIGHT_DECAY = 5e-4
_EARLY_STOP_PATIENCE = 20


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #

def _load_samples(
    split: str,
    data_dir: Optional[str],
) -> List[Dict[str, Any]]:
    """Load raw Hateful Memes samples for one official split."""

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
# Graph construction
# --------------------------------------------------------------------------- #

def _build_dataset(
    data_dir: Optional[str],
    samples: List[Dict[str, Any]],
    text_encoder,
    image_encoder,
) -> List[Any]:
    """Encode complete text+image samples and build PyG graphs.

    Missing/corrupt images are skipped instead of falling back to
    text-only graphs.
    """

    from graph.graph_builder import build_graph
    from PIL import Image

    dataset: List[Any] = []

    total = len(samples)
    skipped_missing_image = 0
    skipped_image_error = 0
    skipped_other_error = 0

    for i, sample in enumerate(samples):

        sample_id = str(
            sample.get(
                "id",
                i,
            )
        )

        try:
            # --------------------------------------------------------------- #
            # TEXT
            # --------------------------------------------------------------- #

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

            text_out = text_encoder.encode(text)

            elements = list(
                text_out.get(
                    "elements",
                    [],
                )
            )

            if not elements:
                print(
                    f"[CHEM][train] sample {sample_id}: "
                    f"no text elements; skipping."
                )
                skipped_other_error += 1
                continue

            # --------------------------------------------------------------- #
            # IMAGE
            # --------------------------------------------------------------- #

            img_field = sample.get("img")

            if not img_field:
                print(
                    f"[CHEM][train] sample {sample_id}: "
                    f"missing image path; skipping."
                )
                skipped_missing_image += 1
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
                        f"[CHEM][train] sample {sample_id}: "
                        f"image file not found: {img_path}; "
                        f"skipping."
                    )
                    skipped_missing_image += 1
                    continue

                try:
                    with Image.open(img_path) as pil_image:
                        image = pil_image.convert("RGB")

                except Exception as img_exc:
                    print(
                        f"[CHEM][train] sample {sample_id}: "
                        f"image could not be opened "
                        f"({img_exc}); skipping."
                    )
                    skipped_image_error += 1
                    continue

            else:
                try:
                    image = img_field.convert("RGB")
                except Exception as img_exc:
                    print(
                        f"[CHEM][train] sample {sample_id}: "
                        f"invalid image object "
                        f"({img_exc}); skipping."
                    )
                    skipped_image_error += 1
                    continue

            # --------------------------------------------------------------- #
            # IMAGE ENCODING
            # --------------------------------------------------------------- #

            try:
                image_out = image_encoder.encode(
                    image
                )

            except Exception as img_exc:
                print(
                    f"[CHEM][train] sample {sample_id}: "
                    f"image encoding failed "
                    f"({img_exc}); skipping."
                )
                skipped_image_error += 1
                continue

            image_elements = list(
                image_out.get(
                    "elements",
                    [],
                )
            )

            if not image_elements:
                print(
                    f"[CHEM][train] sample {sample_id}: "
                    f"image produced no elements; skipping."
                )
                skipped_image_error += 1
                continue

            elements.extend(
                image_elements
            )

            # --------------------------------------------------------------- #
            # CONTENT COMPOSITION GRAPH
            # --------------------------------------------------------------- #

            graph_dict = build_graph(
                elements,
                label,
            )

            data = graph_dict["data"]

            dataset.append(data)

        except Exception as exc:
            print(
                f"[CHEM][train] sample {sample_id}: "
                f"graph construction failed "
                f"({exc}); skipping."
            )
            skipped_other_error += 1

        if (
            (i + 1) % 100 == 0
            or (i + 1) == total
        ):
            print(
                f"[CHEM][train] processed "
                f"{i + 1}/{total} samples"
            )

    print(
        f"[CHEM][train] Dataset build summary: "
        f"input={total}, "
        f"graphs={len(dataset)}, "
        f"missing_images={skipped_missing_image}, "
        f"image_errors={skipped_image_error}, "
        f"other_errors={skipped_other_error}"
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
            if len(set(y_true)) > 1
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
    """Evaluate the model and return metrics and loss."""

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

    metrics = _compute_metrics(
        y_true,
        y_prob,
    )

    return {
        "metrics": metrics,
        "loss": (
            total_loss /
            max(n_batches, 1)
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
    """Train for one epoch."""

    model.train()

    total_loss = 0.0
    n_batches = 0

    for batch in loader:

        batch = batch.to(device)

        optimizer.zero_grad()

        log_probs = model(
            batch.x.float(),
            batch.edge_index,
            batch.batch,
        )

        target = batch.y.view(-1).long()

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
        total_loss /
        max(n_batches, 1)
    )


def train(
    epochs: int = 100,
    batch_size: int = 32,
    data_dir: Optional[str] = None,
    wandb_project: str = "chem",
) -> Optional[str]:
    """Run CHEM GAT training and evaluation."""

    # ----------------------------------------------------------------------- #
    # DEVICE
    # ----------------------------------------------------------------------- #

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"[CHEM][train] Using device: {device}"
    )

    # ----------------------------------------------------------------------- #
    # W&B
    # ----------------------------------------------------------------------- #

    wandb = _init_wandb(
        wandb_project,
        epochs,
        batch_size,
    )

    # ----------------------------------------------------------------------- #
    # ENCODERS
    # ----------------------------------------------------------------------- #

    print(
        "[CHEM][train] Loading text + image "
        "encoders (once) ..."
    )

    from encoders.text_encoder import TextEncoder
    from encoders.image_encoder import ImageEncoder

    text_encoder = TextEncoder(
        device=str(device)
    )

    image_encoder = ImageEncoder(
        device=str(device)
    )

    # ----------------------------------------------------------------------- #
    # OFFICIAL SPLITS
    # ----------------------------------------------------------------------- #

    print(
        "[CHEM][train] Loading Hateful Memes "
        "official splits ..."
    )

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
            "official splits are empty; "
            "aborting training."
        )

        _wandb_finish(wandb)

        return None

    # ----------------------------------------------------------------------- #
    # BUILD GRAPH DATASETS
    # ----------------------------------------------------------------------- #

    print(
        "[CHEM][train] Building training graphs ..."
    )

    train_dataset = _build_dataset(
        data_dir,
        train_samples,
        text_encoder,
        image_encoder,
    )

    print(
        "[CHEM][train] Building validation graphs ..."
    )

    val_dataset = _build_dataset(
        data_dir,
        dev_samples,
        text_encoder,
        image_encoder,
    )

    print(
        "[CHEM][train] Building test graphs ..."
    )

    test_dataset = _build_dataset(
        data_dir,
        test_samples,
        text_encoder,
        image_encoder,
    )

    print(
        "[CHEM][train] Graphs -> "
        f"train={len(train_dataset)} "
        f"val={len(val_dataset)} "
        f"test={len(test_dataset)}"
    )

    if (
        not train_dataset
        or not val_dataset
        or not test_dataset
    ):
        print(
            "[CHEM][train] ERROR: one or more "
            "graph datasets are empty; "
            "aborting training."
        )

        _wandb_finish(wandb)

        return None

    # ----------------------------------------------------------------------- #
    # DATALOADERS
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
    # MODEL
    # ----------------------------------------------------------------------- #

    model = CHEMGraphAttentionNetwork().to(
        device
    )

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
    # TRAINING LOOP
    # ----------------------------------------------------------------------- #

    best_val_f1 = -1.0
    epochs_without_improvement = 0

    print(
        "[CHEM][train] Starting training ..."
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
                "val_loss": val_eval["loss"],
                **{
                    f"val_{k}": v
                    for k, v in val_metrics.items()
                },
            },
        )

        # ------------------------------------------------------------------- #
        # BEST CHECKPOINT
        # ------------------------------------------------------------------- #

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
                f"saved -> "
                f"{_BEST_CHECKPOINT_PATH}"
            )

        else:

            epochs_without_improvement += 1

            if (
                epochs_without_improvement
                >= _EARLY_STOP_PATIENCE
            ):

                print(
                    f"[CHEM][train] early stopping "
                    f"at epoch {epoch} "
                    f"(no val F1 improvement in "
                    f"{_EARLY_STOP_PATIENCE} epochs)."
                )

                break

    # ----------------------------------------------------------------------- #
    # FINAL TEST EVALUATION
    # ----------------------------------------------------------------------- #

    print(
        "[CHEM][train] Loading best checkpoint "
        "for test evaluation ..."
    )

    if os.path.isfile(
        _BEST_CHECKPOINT_PATH
    ):

        checkpoint = torch.load(
            _BEST_CHECKPOINT_PATH,
            map_location=device,
        )

        model.load_state_dict(
            checkpoint["state_dict"]
        )

    else:

        print(
            "[CHEM][train] WARNING: best checkpoint "
            "was not found."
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

    print(
        f"[CHEM][train] accuracy : "
        f"{test_metrics.get('accuracy', 0.0):.4f}"
    )

    print(
        f"[CHEM][train] precision: "
        f"{test_metrics.get('precision', 0.0):.4f}"
    )

    print(
        f"[CHEM][train] recall   : "
        f"{test_metrics.get('recall', 0.0):.4f}"
    )

    print(
        f"[CHEM][train] f1       : "
        f"{test_metrics.get('f1', 0.0):.4f}"
    )

    print(
        f"[CHEM][train] auc      : "
        f"{test_metrics.get('auc', 0.0):.4f}"
    )

    _wandb_log(
        wandb,
        {
            f"test_{k}": v
            for k, v in test_metrics.items()
        },
    )

    _wandb_finish(wandb)

    return _BEST_CHECKPOINT_PATH


# --------------------------------------------------------------------------- #
# W&B helpers
# --------------------------------------------------------------------------- #

def _init_wandb(
    project: str,
    epochs: int,
    batch_size: int,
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
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": _LEARNING_RATE,
                "weight_decay": _WEIGHT_DECAY,
                "early_stop_patience":
                    _EARLY_STOP_PATIENCE,
                "architecture":
                    "GAT(768->256x8->2)",
                "dataset_split":
                    "official_train_dev_test",
                "image_policy":
                    "skip_missing_or_invalid",
            },
        )

        print(
            f"[CHEM][train] "
            f"Weights & Biases initialised "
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
    """Log metrics to W&B if available."""

    if wandb is None:
        return

    try:
        wandb.log(payload)
    except Exception:
        pass


def _wandb_finish(
    wandb,
) -> None:
    """Finish W&B run if active."""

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
    """Parse CLI arguments and start training."""

    parser = argparse.ArgumentParser(
        description=
        "Train the CHEM GAT harm classifier."
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Maximum number of epochs.",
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
        "--wandb_project",
        "--wandb-project",
        dest="wandb_project",
        type=str,
        default="chem",
        help="Weights & Biases project name.",
    )

    args = parser.parse_args()

    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        data_dir=args.data_dir,
        wandb_project=args.wandb_project,
    )


if __name__ == "__main__":
    main()