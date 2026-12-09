from __future__ import annotations

import argparse
import glob
import os

import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch_geometric.loader import DataLoader

from model.gat_model import CHEMGraphAttentionNetwork


CACHE_DIR = r"E:\policy-guard-data\chem_graph_cache"


def newest_cache(pattern: str) -> str:
    paths = glob.glob(
        os.path.join(
            CACHE_DIR,
            pattern,
        )
    )

    if not paths:
        raise RuntimeError(
            f"No cache found for pattern: {pattern}"
        )

    return max(
        paths,
        key=os.path.getmtime,
    )


def load_graphs(path: str):
    cache = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    graphs = cache.get(
        "graphs",
        [],
    )

    if not graphs:
        raise RuntimeError(
            f"No graphs found in {path}"
        )

    return graphs


def predict(model, graphs):
    loader = DataLoader(
        graphs,
        batch_size=32,
        shuffle=False,
    )

    labels = []
    probabilities = []

    model.eval()

    with torch.no_grad():

        for batch in loader:

            output = model(
                batch.x.float(),
                batch.edge_index,
                batch.batch,
            )

            probs = torch.exp(
                output
            )[:, 1]

            probabilities.extend(
                probs.cpu().tolist()
            )

            labels.extend(
                batch.y.view(-1)
                .cpu()
                .tolist()
            )

    return labels, probabilities


def find_threshold(
    labels,
    probabilities,
):
    best_threshold = 0.5
    best_f1 = -1.0

    for i in range(1, 100):

        threshold = i / 100.0

        predictions = [
            1 if p >= threshold else 0
            for p in probabilities
        ]

        score = f1_score(
            labels,
            predictions,
            zero_division=0,
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = threshold

    return best_threshold


def calculate(
    labels,
    probabilities,
    threshold,
):

    predictions = [
        1 if p >= threshold else 0
        for p in probabilities
    ]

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


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to the Text+Image GAT checkpoint.",
    )

    args = parser.parse_args()

    checkpoint_path = os.path.abspath(
        args.checkpoint
    )

    if not os.path.isfile(
        checkpoint_path
    ):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    print("=" * 70)
    print(
        "TEXT + IMAGE TRAIN / VALIDATION GAP AUDIT"
    )
    print("=" * 70)

    print()
    print(
        "Checkpoint:",
        checkpoint_path,
    )

    train_path = newest_cache(
        "train_text_image_v*.pt"
    )

    val_path = newest_cache(
        "dev_text_image_v*.pt"
    )

    print(
        "Train cache:",
        os.path.basename(
            train_path
        ),
    )

    print(
        "Validation cache:",
        os.path.basename(
            val_path
        ),
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    print()
    print(
        "Checkpoint epoch:",
        checkpoint.get(
            "epoch"
        ),
    )

    print(
        "Checkpoint val F1:",
        checkpoint.get(
            "val_f1"
        ),
    )

    model = CHEMGraphAttentionNetwork(
        dropout=0.3
    )

    model.load_state_dict(
        checkpoint[
            "state_dict"
        ]
    )

    train_graphs = load_graphs(
        train_path
    )

    val_graphs = load_graphs(
        val_path
    )

    print()
    print(
        "Train graphs:",
        len(train_graphs),
    )

    print(
        "Validation graphs:",
        len(val_graphs),
    )

    print()
    print(
        "Running train inference..."
    )

    train_labels, train_probs = predict(
        model,
        train_graphs,
    )

    print(
        "Running validation inference..."
    )

    val_labels, val_probs = predict(
        model,
        val_graphs,
    )

    threshold = find_threshold(
        val_labels,
        val_probs,
    )

    train_metrics = calculate(
        train_labels,
        train_probs,
        threshold,
    )

    val_metrics = calculate(
        val_labels,
        val_probs,
        threshold,
    )

    print()
    print(
        f"Validation-selected threshold: "
        f"{threshold:.2f}"
    )

    print()
    print("TRAIN")

    for name, value in train_metrics.items():

        print(
            f"{name.upper():9s}: "
            f"{value:.4f}"
        )

    print()
    print("VALIDATION")

    for name, value in val_metrics.items():

        print(
            f"{name.upper():9s}: "
            f"{value:.4f}"
        )

    print()
    print("=" * 70)
    print("AUDIT COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()