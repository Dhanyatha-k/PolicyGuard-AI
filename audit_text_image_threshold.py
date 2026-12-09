from __future__ import annotations

import os
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from model.gat_model import CHEMGraphAttentionNetwork


CACHE_DIR = r"E:\policy-guard-data\chem_graph_cache"
CHECKPOINT_DIR = r"model\checkpoints"


def load_cache(path):
    return torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )


def predict(model, graphs):
    model.eval()

    labels = []
    probabilities = []

    with torch.no_grad():
        for graph in graphs:

            batch = torch.zeros(
                graph.x.size(0),
                dtype=torch.long,
            )

            output = model(
                graph.x.float(),
                graph.edge_index,
                batch,
            )

            probs = torch.exp(output)[0]

            labels.append(
                int(graph.y.view(-1)[0].item())
            )

            probabilities.append(
                float(probs[1].item())
            )

    return labels, probabilities


def metrics(labels, probabilities, threshold):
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
    }


def main():

    checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        "baseline_gat_lr001_dropout03.pt",
    )

    dev_path = os.path.join(
        CACHE_DIR,
        "dev_text_image_v3.pt",
    )

    test_path = os.path.join(
        CACHE_DIR,
        "test_text_image_v3.pt",
    )

    print("=" * 70)
    print("TEXT + IMAGE THRESHOLD AUDIT")
    print("=" * 70)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model = CHEMGraphAttentionNetwork(
        dropout=0.3
    )

    model.load_state_dict(
        checkpoint["state_dict"]
    )

    dev = load_cache(dev_path)
    test = load_cache(test_path)

    print()
    print("Validation graphs:", len(dev["graphs"]))
    print("Test graphs:", len(test["graphs"]))

    dev_labels, dev_probs = predict(
        model,
        dev["graphs"],
    )

    test_labels, test_probs = predict(
        model,
        test["graphs"],
    )

    dev_auc = roc_auc_score(
        dev_labels,
        dev_probs,
    )

    test_auc = roc_auc_score(
        test_labels,
        test_probs,
    )

    print()
    print(
        f"Validation AUROC: {dev_auc:.4f}"
    )

    print(
        f"Test AUROC:       {test_auc:.4f}"
    )

    # --------------------------------------------------------------
    # Find threshold ONLY on validation data.
    # --------------------------------------------------------------

    best_threshold = 0.5
    best_f1 = -1.0
    best_metrics = None

    for i in range(1, 100):
        threshold = i / 100.0

        result = metrics(
            dev_labels,
            dev_probs,
            threshold,
        )

        if result["f1"] > best_f1:
            best_f1 = result["f1"]
            best_threshold = threshold
            best_metrics = result

    print()
    print("BEST VALIDATION THRESHOLD")
    print(
        f"Threshold : {best_threshold:.2f}"
    )

    print(
        f"Accuracy  : {best_metrics['accuracy']:.4f}"
    )

    print(
        f"Precision : {best_metrics['precision']:.4f}"
    )

    print(
        f"Recall    : {best_metrics['recall']:.4f}"
    )

    print(
        f"F1        : {best_metrics['f1']:.4f}"
    )

    # --------------------------------------------------------------
    # Apply validation-selected threshold to untouched TEST data.
    # --------------------------------------------------------------

    test_metrics = metrics(
        test_labels,
        test_probs,
        best_threshold,
    )

    print()
    print("FINAL TEST USING VALIDATION THRESHOLD")
    print(
        f"Threshold : {best_threshold:.2f}"
    )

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
        f"AUROC     : {test_auc:.4f}"
    )

    print()
    print("=" * 70)
    print("THRESHOLD AUDIT COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()