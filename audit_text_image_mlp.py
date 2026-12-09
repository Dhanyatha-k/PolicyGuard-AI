from __future__ import annotations

import glob
import os

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


CACHE_DIR = r"E:\policy-guard-data\chem_graph_cache"


def newest(pattern: str) -> str:
    paths = glob.glob(
        os.path.join(
            CACHE_DIR,
            pattern,
        )
    )

    if not paths:
        raise RuntimeError(
            f"No cache found for: {pattern}"
        )

    return max(
        paths,
        key=os.path.getmtime,
    )


def load_features(path: str):
    cache = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    X = []
    y = []

    for graph in cache["graphs"]:

        # The current CCG stores node-level embeddings.
        # Mean-pool them to obtain a fixed-size graph representation.
        feature = (
            graph.x.float()
            .mean(dim=0)
            .numpy()
        )

        X.append(feature)

        y.append(
            int(
                graph.y.view(-1)[0].item()
            )
        )

    return (
        np.asarray(
            X,
            dtype=np.float32,
        ),
        np.asarray(
            y,
            dtype=np.int64,
        ),
    )


class FusionMLP(nn.Module):

    def __init__(
        self,
        input_dim: int,
    ):
        super().__init__()

        hidden_dim = max(
            64,
            min(
                512,
                input_dim // 2,
            ),
        )

        self.network = nn.Sequential(
            nn.Linear(
                input_dim,
                hidden_dim,
            ),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(
                hidden_dim,
                hidden_dim // 2,
            ),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(
                hidden_dim // 2,
                2,
            ),
        )

    def forward(self, x):
        return self.network(x)


def evaluate(
    model,
    loader,
    criterion,
):
    model.eval()

    total_loss = 0.0
    batches = 0

    labels = []
    probabilities = []

    with torch.no_grad():

        for X, y in loader:

            logits = model(X)

            loss = criterion(
                logits,
                y,
            )

            total_loss += float(
                loss.item()
            )

            batches += 1

            probs = torch.softmax(
                logits,
                dim=1,
            )[:, 1]

            probabilities.extend(
                probs.cpu().numpy()
            )

            labels.extend(
                y.cpu().numpy()
            )

    return (
        total_loss / max(batches, 1),
        np.asarray(labels),
        np.asarray(probabilities),
    )


def metrics(
    labels,
    probabilities,
    threshold,
):
    predictions = (
        probabilities >= threshold
    ).astype(np.int64)

    return {
        "accuracy": accuracy_score(
            labels,
            predictions,
        ),
        "precision": precision_score(
            labels,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            labels,
            predictions,
            zero_division=0,
        ),
        "f1": f1_score(
            labels,
            predictions,
            zero_division=0,
        ),
        "auroc": roc_auc_score(
            labels,
            probabilities,
        ),
    }


def find_threshold(
    labels,
    probabilities,
):
    best_threshold = 0.5
    best_f1 = -1.0

    for i in range(5, 96):
        threshold = i / 100.0

        result = metrics(
            labels,
            probabilities,
            threshold,
        )

        if result["f1"] > best_f1:
            best_f1 = result["f1"]
            best_threshold = threshold

    return best_threshold


def main():

    print("=" * 70)
    print("TEXT + IMAGE MLP FUSION BASELINE")
    print("=" * 70)

    train_path = newest(
        "train_text_image_v*.pt"
    )

    val_path = newest(
        "dev_text_image_v*.pt"
    )

    print()
    print(
        "Train:",
        os.path.basename(train_path),
    )

    print(
        "Validation:",
        os.path.basename(val_path),
    )

    X_train, y_train = load_features(
        train_path
    )

    X_val, y_val = load_features(
        val_path
    )

    print()
    print(
        "Train shape:",
        X_train.shape,
    )

    print(
        "Validation shape:",
        X_val.shape,
    )

    # Fit scaling ONLY on training data.
    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        X_train
    ).astype(np.float32)

    X_val = scaler.transform(
        X_val
    ).astype(np.float32)

    train_dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train),
    )

    val_dataset = TensorDataset(
        torch.from_numpy(X_val),
        torch.from_numpy(y_val),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=64,
        shuffle=False,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "Device:",
        device,
    )

    model = FusionMLP(
        input_dim=X_train.shape[1]
    ).to(device)

    # Balanced loss derived from the training labels.
    counts = np.bincount(
        y_train,
        minlength=2,
    )

    weights = len(y_train) / (
        2.0 * counts
    )

    class_weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=device,
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4,
    )

    best_val_f1 = -1.0
    best_state = None
    patience = 8
    stale = 0

    print()
    print("Training...")

    for epoch in range(1, 51):

        model.train()

        for X, y in train_loader:

            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            logits = model(X)

            loss = criterion(
                logits,
                y,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

        model.eval()

        with torch.no_grad():

            val_logits = model(
                torch.from_numpy(
                    X_val
                ).to(device)
            )

            val_probs = torch.softmax(
                val_logits,
                dim=1,
            )[:, 1].cpu().numpy()

        threshold = find_threshold(
            y_val,
            val_probs,
        )

        val_metrics = metrics(
            y_val,
            val_probs,
            threshold,
        )

        print(
            f"Epoch {epoch:02d} | "
            f"val_auc={val_metrics['auroc']:.4f} | "
            f"val_f1={val_metrics['f1']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"threshold={threshold:.2f}"
        )

        if (
            val_metrics["f1"]
            > best_val_f1
        ):

            best_val_f1 = (
                val_metrics["f1"]
            )

            best_state = {
                key: value.detach()
                .cpu()
                .clone()
                for key, value
                in model.state_dict().items()
            }

            stale = 0

        else:

            stale += 1

            if stale >= patience:
                print(
                    "Early stopping."
                )
                break

    if best_state is None:
        raise RuntimeError(
            "No best model state was saved."
        )

    model.load_state_dict(
        best_state
    )

    # Final validation inference.
    model.eval()

    with torch.no_grad():

        val_logits = model(
            torch.from_numpy(
                X_val
            ).to(device)
        )

        val_probs = torch.softmax(
            val_logits,
            dim=1,
        )[:, 1].cpu().numpy()

    threshold = find_threshold(
        y_val,
        val_probs,
    )

    val_result = metrics(
        y_val,
        val_probs,
        threshold,
    )

    # Training metrics at the same validation-selected threshold.
    with torch.no_grad():

        train_logits = model(
            torch.from_numpy(
                X_train
            ).to(device)
        )

        train_probs = torch.softmax(
            train_logits,
            dim=1,
        )[:, 1].cpu().numpy()

    train_result = metrics(
        y_train,
        train_probs,
        threshold,
    )

    print()
    print("=" * 70)
    print("FINAL MLP BASELINE")
    print("=" * 70)

    print()
    print("Validation-selected threshold:", threshold)

    print()
    print("TRAIN")

    for key, value in train_result.items():
        print(
            f"{key.upper():10s}: {value:.4f}"
        )

    print()
    print("VALIDATION")

    for key, value in val_result.items():
        print(
            f"{key.upper():10s}: {value:.4f}"
        )

    print()
    print("=" * 70)


if __name__ == "__main__":
    main()