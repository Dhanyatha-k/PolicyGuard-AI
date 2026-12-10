"""
Train the proper Text + Image fusion model for CHEM.

Data:
    Train: E:/policy-guard-data/chem_graph_cache/train_text_image_v3.pt
    Dev:   E:/policy-guard-data/chem_graph_cache/dev_text_image_v3.pt
    Test:  E:/policy-guard-data/chem_graph_cache/test_text_image_v3.pt

Important:
    - Only text_0 and image_0 are used.
    - Derived policy-category nodes are ignored as separate inputs.
    - Standardization is fitted ONLY on the training split.
    - The test split is NOT used for model selection.
"""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from model.text_image_fusion import (
    TextImageFusionModel,
    extract_text_image_features,
)


# ============================================================
# Configuration
# ============================================================

TRAIN_CACHE = Path(
    r"E:\policy-guard-data\chem_graph_cache\train_text_image_v3.pt"
)

DEV_CACHE = Path(
    r"E:\policy-guard-data\chem_graph_cache\dev_text_image_v3.pt"
)

TEST_CACHE = Path(
    r"E:\policy-guard-data\chem_graph_cache\test_text_image_v3.pt"
)

CHECKPOINT_DIR = Path("model") / "checkpoints"

CHECKPOINT_PATH = CHECKPOINT_DIR / "best_text_image_fusion.pt"

RESULTS_PATH = CHECKPOINT_DIR / "text_image_fusion_results.json"

SEED = 42

BATCH_SIZE = 64

EPOCHS = 40

LEARNING_RATE = 2e-4

WEIGHT_DECAY = 1e-3

DROPOUT = 0.30

EARLY_STOPPING_PATIENCE = 7

GRAD_CLIP_NORM = 1.0


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed: int) -> None:
    """Make training as reproducible as practical."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # CPU is expected in the current environment.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# Device
# ============================================================

def get_device() -> torch.device:
    """Use CUDA if genuinely available, otherwise CPU."""

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# Cache loading
# ============================================================

def load_cache(path: Path) -> Dict:
    """Load one graph cache safely."""

    if not path.exists():
        raise FileNotFoundError(f"Cache not found: {path}")

    data = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(data, dict):
        raise ValueError(f"Unexpected cache format in {path}")

    if "graphs" not in data:
        raise ValueError(f"'graphs' missing from cache: {path}")

    return data


def extract_split(
    path: Path,
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """
    Extract base text and base image features.

    Returns:
        text_features:  [N, 768]
        image_features: [N, 768]
        labels:         list[N]
    """

    data = load_cache(path)

    graphs = data["graphs"]

    if not graphs:
        raise ValueError(f"No graphs found in {path}")

    text_features: List[np.ndarray] = []
    image_features: List[np.ndarray] = []
    labels: List[int] = []

    missing = 0

    for idx, graph in enumerate(graphs):

        try:
            text_feature, image_feature = extract_text_image_features(graph)

        except Exception as exc:
            missing += 1
            raise ValueError(
                f"Could not extract text/image features "
                f"from graph index {idx} in {path}: {exc}"
            ) from exc

        if not hasattr(graph, "y"):
            raise ValueError(
                f"Graph index {idx} in {path} has no label."
            )

        label = int(graph.y.view(-1)[0].item())

        if label not in (0, 1):
            raise ValueError(
                f"Unexpected label {label} in {path} "
                f"at graph index {idx}."
            )

        text_features.append(
            text_feature.detach().cpu().numpy()
        )

        image_features.append(
            image_feature.detach().cpu().numpy()
        )

        labels.append(label)

    if missing:
        raise RuntimeError(
            f"{missing} graphs failed feature extraction in {path}."
        )

    text_array = np.asarray(text_features, dtype=np.float32)

    image_array = np.asarray(image_features, dtype=np.float32)

    labels_array = np.asarray(labels, dtype=np.int64)

    return text_array, image_array, labels_array


# ============================================================
# Validation helpers
# ============================================================

def validate_shapes(
    text_features: np.ndarray,
    image_features: np.ndarray,
    labels: np.ndarray,
    split_name: str,
) -> None:
    """Verify extracted arrays."""

    if text_features.ndim != 2:
        raise ValueError(
            f"{split_name} text features must be 2D, "
            f"got {text_features.shape}"
        )

    if image_features.ndim != 2:
        raise ValueError(
            f"{split_name} image features must be 2D, "
            f"got {image_features.shape}"
        )

    if text_features.shape[1] != 768:
        raise ValueError(
            f"{split_name} text dimension must be 768, "
            f"got {text_features.shape[1]}"
        )

    if image_features.shape[1] != 768:
        raise ValueError(
            f"{split_name} image dimension must be 768, "
            f"got {image_features.shape[1]}"
        )

    if len(text_features) != len(image_features):
        raise ValueError(
            f"{split_name} text/image sample counts differ."
        )

    if len(text_features) != len(labels):
        raise ValueError(
            f"{split_name} feature/label counts differ."
        )


def class_distribution(labels: np.ndarray) -> Dict[int, int]:
    """Return class counts."""

    unique, counts = np.unique(labels, return_counts=True)

    return {
        int(label): int(count)
        for label, count in zip(unique, counts)
    }


# ============================================================
# Metrics
# ============================================================

def compute_metrics(
    y_true: np.ndarray,
    harmful_probability: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    """Compute binary classification metrics."""

    predictions = (
        harmful_probability >= threshold
    ).astype(np.int64)

    metrics = {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
    }

    # AUROC requires both classes.
    if len(np.unique(y_true)) == 2:
        metrics["auroc"] = float(
            roc_auc_score(
                y_true,
                harmful_probability,
            )
        )
    else:
        metrics["auroc"] = float("nan")

    return metrics


def find_best_threshold(
    y_true: np.ndarray,
    harmful_probability: np.ndarray,
) -> Tuple[float, Dict[str, float]]:
    """
    Select threshold on validation data using F1.

    The test set is never involved.
    """

    thresholds = np.linspace(
        0.05,
        0.95,
        181,
    )

    best_threshold = 0.50
    best_metrics = compute_metrics(
        y_true,
        harmful_probability,
        best_threshold,
    )

    for threshold in thresholds:

        metrics = compute_metrics(
            y_true,
            harmful_probability,
            float(threshold),
        )

        if metrics["f1"] > best_metrics["f1"]:

            best_threshold = float(threshold)

            best_metrics = metrics

    return best_threshold, best_metrics


# ============================================================
# Model inference
# ============================================================

@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return labels and harmful probabilities."""

    model.eval()

    all_labels: List[np.ndarray] = []

    all_probabilities: List[np.ndarray] = []

    for text_x, image_x, labels in loader:

        text_x = text_x.to(device)

        image_x = image_x.to(device)

        logits = model(
            text_x,
            image_x,
        )

        probabilities = torch.softmax(
            logits,
            dim=1,
        )[:, 1]

        all_labels.append(
            labels.numpy()
        )

        all_probabilities.append(
            probabilities.cpu().numpy()
        )

    y_true = np.concatenate(all_labels)

    probabilities = np.concatenate(all_probabilities)

    return y_true, probabilities


# ============================================================
# Main training
# ============================================================

def main() -> None:

    set_seed(SEED)

    device = get_device()

    print("=" * 70)
    print("CHEM — Proper Text + Image Fusion Training")
    print("=" * 70)

    print(f"Device: {device}")
    print(f"Seed: {SEED}")
    print()

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    print("Loading training cache...")

    train_text, train_image, train_labels = extract_split(
        TRAIN_CACHE
    )

    print("Loading validation cache...")

    dev_text, dev_image, dev_labels = extract_split(
        DEV_CACHE
    )

    print("Loading test cache...")

    test_text, test_image, test_labels = extract_split(
        TEST_CACHE
    )

    validate_shapes(
        train_text,
        train_image,
        train_labels,
        "TRAIN",
    )

    validate_shapes(
        dev_text,
        dev_image,
        dev_labels,
        "VALIDATION",
    )

    validate_shapes(
        test_text,
        test_image,
        test_labels,
        "TEST",
    )

    print()
    print("DATASET SIZES")
    print(f"Train      : {len(train_labels)}")
    print(f"Validation : {len(dev_labels)}")
    print(f"Test       : {len(test_labels)}")

    print()
    print("CLASS DISTRIBUTION")
    print(f"Train      : {class_distribution(train_labels)}")
    print(f"Validation : {class_distribution(dev_labels)}")
    print(f"Test       : {class_distribution(test_labels)}")

    # --------------------------------------------------------
    # Standardization
    #
    # IMPORTANT:
    # Fit scalers ONLY on training data.
    # --------------------------------------------------------

    print()
    print("Fitting training-only feature scalers...")

    text_scaler = StandardScaler()

    image_scaler = StandardScaler()

    train_text = text_scaler.fit_transform(
        train_text
    ).astype(np.float32)

    train_image = image_scaler.fit_transform(
        train_image
    ).astype(np.float32)

    dev_text = text_scaler.transform(
        dev_text
    ).astype(np.float32)

    dev_image = image_scaler.transform(
        dev_image
    ).astype(np.float32)

    test_text = text_scaler.transform(
        test_text
    ).astype(np.float32)

    test_image = image_scaler.transform(
        test_image
    ).astype(np.float32)

    # --------------------------------------------------------
    # Tensor datasets
    # --------------------------------------------------------

    train_dataset = TensorDataset(
        torch.from_numpy(train_text),
        torch.from_numpy(train_image),
        torch.from_numpy(train_labels),
    )

    dev_dataset = TensorDataset(
        torch.from_numpy(dev_text),
        torch.from_numpy(dev_image),
        torch.from_numpy(dev_labels),
    )

    test_dataset = TensorDataset(
        torch.from_numpy(test_text),
        torch.from_numpy(test_image),
        torch.from_numpy(test_labels),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = TextImageFusionModel(
        input_dim=768,
        projection_dim=256,
        hidden_dim=256,
        dropout=DROPOUT,
        num_classes=2,
    ).to(device)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print()
    print(f"Trainable parameters: {parameter_count:,}")

    # --------------------------------------------------------
    # Class weights
    # --------------------------------------------------------

    class_counts = np.bincount(
        train_labels,
        minlength=2,
    )

    if np.any(class_counts == 0):
        raise ValueError(
            f"Training split missing a class: {class_counts}"
        )

    total = class_counts.sum()

    class_weights = total / (
        2.0 * class_counts
    )

    class_weights_tensor = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device,
    )

    print(
        "Class weights:",
        class_weights_tensor.detach().cpu().numpy(),
    )

    # --------------------------------------------------------
    # Optimizer + loss
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss(
        weight=class_weights_tensor,
        label_smoothing=0.05,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
    )

    # --------------------------------------------------------
    # Training state
    # --------------------------------------------------------

    best_val_auc = -float("inf")

    best_epoch = 0

    best_state = None

    patience_counter = 0

    history: List[Dict[str, float]] = []

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("TRAINING")
    print("=" * 70)

    for epoch in range(1, EPOCHS + 1):

        model.train()

        running_loss = 0.0

        sample_count = 0

        for text_x, image_x, labels in train_loader:

            text_x = text_x.to(device)

            image_x = image_x.to(device)

            labels = labels.to(device)

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(
                text_x,
                image_x,
            )

            loss = criterion(
                logits,
                labels,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                GRAD_CLIP_NORM,
            )

            optimizer.step()

            batch_size = labels.size(0)

            running_loss += (
                loss.item() * batch_size
            )

            sample_count += batch_size

        train_loss = (
            running_loss / sample_count
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        val_true, val_prob = predict(
            model,
            dev_loader,
            device,
        )

        val_threshold, val_metrics = find_best_threshold(
            val_true,
            val_prob,
        )

        scheduler.step(
            val_metrics["auroc"]
        )

        current_lr = optimizer.param_groups[0]["lr"]

        epoch_record = {
            "epoch": float(epoch),
            "train_loss": float(train_loss),
            "val_auroc": float(val_metrics["auroc"]),
            "val_f1": float(val_metrics["f1"]),
            "val_accuracy": float(val_metrics["accuracy"]),
            "val_precision": float(val_metrics["precision"]),
            "val_recall": float(val_metrics["recall"]),
            "val_threshold": float(val_threshold),
            "learning_rate": float(current_lr),
        }

        history.append(epoch_record)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"loss={train_loss:.4f} | "
            f"val_auc={val_metrics['auroc']:.4f} | "
            f"val_f1={val_metrics['f1']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"threshold={val_threshold:.2f} | "
            f"lr={current_lr:.2e}"
        )

        # ----------------------------------------------------
        # Early stopping based on validation AUROC
        # ----------------------------------------------------

        if val_metrics["auroc"] > best_val_auc:

            best_val_auc = val_metrics["auroc"]

            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

            print(
                f"  -> New best model "
                f"(validation AUROC={best_val_auc:.4f})"
            )

        else:

            patience_counter += 1

            if patience_counter >= EARLY_STOPPING_PATIENCE:

                print(
                    f"  -> Early stopping after "
                    f"{epoch} epochs."
                )

                break

    # --------------------------------------------------------
    # Restore best model
    # --------------------------------------------------------

    if best_state is None:
        raise RuntimeError(
            "No best model state was captured."
        )

    model.load_state_dict(best_state)

    # --------------------------------------------------------
    # Final validation selection
    # --------------------------------------------------------

    val_true, val_prob = predict(
        model,
        dev_loader,
        device,
    )

    selected_threshold, val_metrics = find_best_threshold(
        val_true,
        val_prob,
    )

    # --------------------------------------------------------
    # Final test evaluation
    #
    # ONLY NOW is the untouched test split evaluated.
    # --------------------------------------------------------

    test_true, test_prob = predict(
        model,
        test_loader,
        device,
    )

    test_metrics = compute_metrics(
        test_true,
        test_prob,
        selected_threshold,
    )

    # --------------------------------------------------------
    # Save checkpoint
    # --------------------------------------------------------

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "input_dim": 768,
            "projection_dim": 256,
            "hidden_dim": 256,
            "dropout": DROPOUT,
            "num_classes": 2,
        },
        "text_scaler_mean": text_scaler.mean_.astype(
            np.float32
        ),
        "text_scaler_scale": text_scaler.scale_.astype(
            np.float32
        ),
        "image_scaler_mean": image_scaler.mean_.astype(
            np.float32
        ),
        "image_scaler_scale": image_scaler.scale_.astype(
            np.float32
        ),
        "threshold": float(selected_threshold),
        "best_epoch": int(best_epoch),
        "best_val_auroc": float(best_val_auc),
        "seed": SEED,
    }

    torch.save(
        checkpoint,
        CHECKPOINT_PATH,
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    results = {
        "checkpoint": str(
            CHECKPOINT_PATH
        ),
        "best_epoch": int(best_epoch),
        "best_validation_auroc": float(best_val_auc),
        "selected_threshold": float(
            selected_threshold
        ),
        "validation": val_metrics,
        "test": test_metrics,
        "dataset_sizes": {
            "train": int(len(train_labels)),
            "validation": int(len(dev_labels)),
            "test": int(len(test_labels)),
        },
        "class_distribution": {
            "train": class_distribution(train_labels),
            "validation": class_distribution(dev_labels),
            "test": class_distribution(test_labels),
        },
        "training_config": {
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "epochs_requested": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "dropout": DROPOUT,
            "early_stopping_patience": (
                EARLY_STOPPING_PATIENCE
            ),
            "gradient_clip_norm": GRAD_CLIP_NORM,
        },
        "history": history,
    }

    with RESULTS_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=2,
        )

    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("BEST MODEL")
    print("=" * 70)

    print(f"Best epoch       : {best_epoch}")
    print(
        f"Validation AUROC: "
        f"{best_val_auc:.4f}"
    )
    print(
        f"Selected threshold: "
        f"{selected_threshold:.2f}"
    )

    print()
    print("VALIDATION")
    print(
        f"Accuracy  : {val_metrics['accuracy']:.4f}"
    )
    print(
        f"Precision : {val_metrics['precision']:.4f}"
    )
    print(
        f"Recall    : {val_metrics['recall']:.4f}"
    )
    print(
        f"F1        : {val_metrics['f1']:.4f}"
    )
    print(
        f"AUROC     : {val_metrics['auroc']:.4f}"
    )

    print()
    print("FINAL TEST")
    print(
        f"Accuracy  : {test_metrics['accuracy']:.4f}"
    )
    print(
        f"Precision : {test_metrics['precision']:.4f}"
    )
    print(
        f"Recall    : {test_metrics['recall']:.4f}"
    )
    print(
        f"F1        : {test_metrics['f1']:.4f}"
    )
    print(
        f"AUROC     : {test_metrics['auroc']:.4f}"
    )

    print()
    print(
        f"Checkpoint saved to: "
        f"{CHECKPOINT_PATH}"
    )

    print(
        f"Results saved to: "
        f"{RESULTS_PATH}"
    )


if __name__ == "__main__":
    main()