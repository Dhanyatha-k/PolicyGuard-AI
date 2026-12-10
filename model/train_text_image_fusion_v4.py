
"""
CHEM - TEXT + IMAGE FUSION V4 TRAINING

Uses:
    Train: E:/policy-guard-data/chem_graph_cache_v4/train_text_image_v4.pt
    Dev:   E:/policy-guard-data/chem_graph_cache_v4/dev_text_image_v4.pt

Saves:
    model/checkpoints/best_text_image_fusion_v4.pt
    model/checkpoints/text_image_fusion_v4_results.json

Only the training and validation splits are used.
No test cache is required.
"""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from model.text_image_fusion import (
    TextImageFusionModel,
    extract_text_image_features,
)


# ============================================================
# CONFIGURATION
# ============================================================

TRAIN_CACHE = Path(
    r"E:\policy-guard-data\chem_graph_cache_v4\train_text_image_v4.pt"
)

DEV_CACHE = Path(
    r"E:\policy-guard-data\chem_graph_cache_v4\dev_text_image_v4.pt"
)

CHECKPOINT_DIR = Path("model") / "checkpoints"

CHECKPOINT_PATH = (
    CHECKPOINT_DIR / "best_text_image_fusion_v4.pt"
)

RESULTS_PATH = (
    CHECKPOINT_DIR / "text_image_fusion_v4_results.json"
)

SEED = 42
BATCH_SIZE = 64
EPOCHS = 40
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-3
DROPOUT = 0.30
PATIENCE = 7
GRAD_CLIP = 1.0


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# CACHE LOADING
# ============================================================

def load_cache(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Cache not found: {path}"
        )

    data = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(data, dict):
        raise ValueError("Unexpected cache format.")

    if "graphs" not in data:
        raise ValueError("'graphs' missing from cache.")

    return data


def extract_split(path):

    data = load_cache(path)
    graphs = data["graphs"]

    if not graphs:
        raise ValueError(f"No graphs found in {path}")

    text_features = []
    image_features = []
    labels = []

    print(f"Extracting {len(graphs)} graphs from {path.name}")

    for index, graph in enumerate(graphs):

        try:
            text_feature, image_feature = (
                extract_text_image_features(graph)
            )

        except Exception as exc:
            raise ValueError(
                f"Feature extraction failed at graph {index}: {exc}"
            ) from exc

        if not hasattr(graph, "y"):
            raise ValueError(
                f"Graph {index} has no label."
            )

        label = int(graph.y.view(-1)[0].item())

        if label not in (0, 1):
            raise ValueError(
                f"Unexpected label {label} at graph {index}"
            )

        text_features.append(
            text_feature.detach().cpu().numpy()
        )

        image_features.append(
            image_feature.detach().cpu().numpy()
        )

        labels.append(label)

    text_features = np.asarray(
        text_features,
        dtype=np.float32,
    )

    image_features = np.asarray(
        image_features,
        dtype=np.float32,
    )

    labels = np.asarray(
        labels,
        dtype=np.int64,
    )

    if text_features.shape[1] != 768:
        raise ValueError(
            f"Expected text dimension 768, got {text_features.shape}"
        )

    if image_features.shape[1] != 768:
        raise ValueError(
            f"Expected image dimension 768, got {image_features.shape}"
        )

    return text_features, image_features, labels


# ============================================================
# METRICS
# ============================================================

def compute_metrics(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(np.int64)

    metrics = {
        "threshold": float(threshold),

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

        "confusion_matrix": confusion_matrix(
            y_true,
            predictions,
        ).tolist(),
    }

    if len(np.unique(y_true)) == 2:
        metrics["auroc"] = float(
            roc_auc_score(
                y_true,
                probabilities,
            )
        )
    else:
        metrics["auroc"] = 0.0

    return metrics


def find_best_threshold(y_true, probabilities):

    thresholds = np.linspace(0.05, 0.95, 181)

    best_threshold = 0.50

    best_metrics = compute_metrics(
        y_true,
        probabilities,
        best_threshold,
    )

    for threshold in thresholds:

        metrics = compute_metrics(
            y_true,
            probabilities,
            float(threshold),
        )

        if metrics["f1"] > best_metrics["f1"]:
            best_threshold = float(threshold)
            best_metrics = metrics

    return best_threshold, best_metrics


# ============================================================
# PREDICTION
# ============================================================

@torch.no_grad()
def predict(model, loader, device):

    model.eval()

    all_labels = []
    all_probabilities = []

    for text_x, image_x, labels in loader:

        text_x = text_x.to(device)
        image_x = image_x.to(device)

        logits = model(text_x, image_x)

        probabilities = torch.softmax(
            logits,
            dim=1,
        )[:, 1]

        all_labels.append(labels.numpy())

        all_probabilities.append(
            probabilities.cpu().numpy()
        )

    return (
        np.concatenate(all_labels),
        np.concatenate(all_probabilities),
    )


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    set_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("CHEM - TEXT + IMAGE FUSION V4 TRAINING")
    print("=" * 65)

    print("Device:", device)

    # --------------------------------------------------------
    # LOAD TRAINING AND VALIDATION DATA
    # --------------------------------------------------------

    print("\nLoading training cache...")

    train_text, train_image, train_labels = (
        extract_split(TRAIN_CACHE)
    )

    print("\nLoading validation cache...")

    dev_text, dev_image, dev_labels = (
        extract_split(DEV_CACHE)
    )

    print("\nDATASET SIZES")
    print("Training:", len(train_labels))
    print("Validation:", len(dev_labels))

    print("\nCLASS DISTRIBUTION")
    print(
        "Training:",
        dict(zip(*np.unique(
            train_labels,
            return_counts=True,
        )))
    )

    print(
        "Validation:",
        dict(zip(*np.unique(
            dev_labels,
            return_counts=True,
        )))
    )

    # --------------------------------------------------------
    # FEATURE STANDARDIZATION
    # Fit ONLY on training data
    # --------------------------------------------------------

    print("\nStandardizing features...")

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

    # --------------------------------------------------------
    # TENSOR DATASETS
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

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = TextImageFusionModel(
        input_dim=768,
        projection_dim=256,
        hidden_dim=256,
        dropout=DROPOUT,
        num_classes=2,
    ).to(device)

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        f"\nTrainable parameters: {parameter_count:,}"
    )

    # --------------------------------------------------------
    # CLASS WEIGHTS
    # --------------------------------------------------------

    class_counts = np.bincount(
        train_labels,
        minlength=2,
    )

    if np.any(class_counts == 0):
        raise ValueError(
            "Training data is missing a class."
        )

    total = class_counts.sum()

    class_weights = total / (
        2.0 * class_counts
    )

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device,
    )

    print("Class weights:", class_weights.cpu().numpy())

    # --------------------------------------------------------
    # LOSS AND OPTIMIZER
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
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
    # TRAINING STATE
    # --------------------------------------------------------

    best_val_auc = -float("inf")
    best_epoch = 0
    best_state = None
    patience_counter = 0

    history = []

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("STARTING TRAINING")
    print("=" * 65)

    for epoch in range(1, EPOCHS + 1):

        model.train()

        running_loss = 0.0
        sample_count = 0

        for text_x, image_x, labels in train_loader:

            text_x = text_x.to(device)
            image_x = image_x.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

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
                GRAD_CLIP,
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
        # VALIDATION
        # ----------------------------------------------------

        val_true, val_prob = predict(
            model,
            dev_loader,
            device,
        )

        val_threshold, val_metrics = (
            find_best_threshold(
                val_true,
                val_prob,
            )
        )

        scheduler.step(
            val_metrics["auroc"]
        )

        current_lr = optimizer.param_groups[0]["lr"]

        epoch_record = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_auroc": val_metrics["auroc"],
            "val_accuracy": val_metrics["accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_threshold": val_threshold,
            "learning_rate": current_lr,
        }

        history.append(epoch_record)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Loss: {train_loss:.4f} | "
            f"Accuracy: {val_metrics['accuracy']:.4f} | "
            f"F1: {val_metrics['f1']:.4f} | "
            f"AUC: {val_metrics['auroc']:.4f} | "
            f"Threshold: {val_threshold:.2f}"
        )

        # ----------------------------------------------------
        # SAVE BEST MODEL IN MEMORY
        # ----------------------------------------------------

        if val_metrics["auroc"] > best_val_auc:

            best_val_auc = val_metrics["auroc"]
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

            print(
                "  -> New best model saved in memory."
            )

        else:

            patience_counter += 1

            if patience_counter >= PATIENCE:

                print(
                    f"\nEarly stopping at epoch {epoch}."
                )

                break

    # --------------------------------------------------------
    # RESTORE BEST MODEL
    # --------------------------------------------------------

    if best_state is None:
        raise RuntimeError(
            "Training did not produce a valid checkpoint."
        )

    model.load_state_dict(best_state)

    # --------------------------------------------------------
    # FINAL VALIDATION EVALUATION
    # --------------------------------------------------------

    val_true, val_prob = predict(
        model,
        dev_loader,
        device,
    )

    selected_threshold, val_metrics = (
        find_best_threshold(
            val_true,
            val_prob,
        )
    )

    # --------------------------------------------------------
    # SAVE NEW CHECKPOINT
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

        "text_scaler_mean": (
            text_scaler.mean_.astype(np.float32)
        ),

        "text_scaler_scale": (
            text_scaler.scale_.astype(np.float32)
        ),

        "image_scaler_mean": (
            image_scaler.mean_.astype(np.float32)
        ),

        "image_scaler_scale": (
            image_scaler.scale_.astype(np.float32)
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
    # SAVE RESULTS
    # --------------------------------------------------------

    results = {
        "checkpoint": str(CHECKPOINT_PATH),

        "best_epoch": int(best_epoch),

        "best_validation_auroc": float(
            best_val_auc
        ),

        "selected_threshold": float(
            selected_threshold
        ),

        "validation": val_metrics,

        "dataset_sizes": {
            "train": int(len(train_labels)),
            "validation": int(len(dev_labels)),
        },

        "training_config": {
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "epochs_requested": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "dropout": DROPOUT,
            "patience": PATIENCE,
            "gradient_clip": GRAD_CLIP,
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
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("BEST FUSION V4 MODEL")
    print("=" * 65)

    print("Best epoch:", best_epoch)

    print(
        f"Validation AUROC: {best_val_auc:.4f}"
    )

    print(
        f"Selected threshold: {selected_threshold:.2f}"
    )

    print("\nVALIDATION RESULTS")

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
        f"F1-score  : {val_metrics['f1']:.4f}"
    )

    print(
        f"AUROC     : {val_metrics['auroc']:.4f}"
    )

    print("\nConfusion Matrix:")
    print(
        np.array(val_metrics["confusion_matrix"])
    )

    print("\nCheckpoint saved:")
    print(CHECKPOINT_PATH)

    print("\nResults saved:")
    print(RESULTS_PATH)

    print("\nTraining completed successfully.")


if __name__ == "__main__":
    main()
