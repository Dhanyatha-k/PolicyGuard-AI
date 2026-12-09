
"""Analyse the saved CHEM GAT V7 checkpoint on the official dev cache."""

import os
import torch
import numpy as np
from torch_geometric.loader import DataLoader

from model.gat_model import CHEMGraphAttentionNetwork


DATA_CACHE = r"E:\policy-guard-data\chem_graph_cache_v4\dev_text_image_v4.pt"
CHECKPOINT = r"model\checkpoints\best_gat_v7.pt"

BATCH_SIZE = 16

THRESHOLDS = [
    round(x, 2) for x in np.arange(0.30, 0.701, 0.05)
]


def calculate_metrics(y_true, y_pred):
    tn = sum(t == 0 and p == 0 for t, p in zip(y_true, y_pred))
    fp = sum(t == 0 and p == 1 for t, p in zip(y_true, y_pred))
    fn = sum(t == 1 and p == 0 for t, p in zip(y_true, y_pred))
    tp = sum(t == 1 and p == 1 for t, p in zip(y_true, y_pred))

    accuracy = (tp + tn) / max(len(y_true), 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def main():
    print("\n========== CHEM V7 ANALYSIS ==========\n")

    if not os.path.isfile(DATA_CACHE):
        raise FileNotFoundError(f"Validation cache not found: {DATA_CACHE}")

    if not os.path.isfile(CHECKPOINT):
        raise FileNotFoundError(f"V7 checkpoint not found: {CHECKPOINT}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Load existing validation graph cache.
    print("\nLoading validation cache...")
    cache = torch.load(
        DATA_CACHE,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(cache, dict) or cache.get("cache_version") != 4:
        raise ValueError("Unexpected or invalid validation cache.")

    dataset = cache.get("graphs", [])

    if not dataset:
        raise ValueError("Validation cache contains no graphs.")

    print("Validation graphs:", len(dataset))

    # Check labels and edge types.
    for i, graph in enumerate(dataset):
        if graph.y is None:
            raise ValueError(f"Graph {i} has no label.")
        if getattr(graph, "edge_type", None) is None:
            raise ValueError(f"Graph {i} has no edge_type.")

    labels = [
        int(graph.y.reshape(-1)[0].item())
        for graph in dataset
    ]

    if any(label not in (0, 1) for label in labels):
        raise ValueError("Invalid labels found in validation cache.")

    print("Safe:", labels.count(0))
    print("Harmful:", labels.count(1))

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    # Load saved V7 checkpoint.
    print("\nLoading V7 checkpoint...")
    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=False,
    )

    model = CHEMGraphAttentionNetwork(dropout=0.3).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    print("Checkpoint epoch:", checkpoint.get("epoch"))
    print("Checkpoint validation F1:", checkpoint.get("val_f1"))
    print("Checkpoint validation accuracy:", checkpoint.get("val_accuracy"))

    # Generate probabilities.
    y_true = []
    y_prob = []

    print("\nGenerating predictions...")

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)

            log_probs = model(
                batch.x.float(),
                batch.edge_index,
                batch.batch,
                batch.edge_type,
            )

            probabilities = torch.exp(log_probs)[:, 1]

            y_true.extend(batch.y.view(-1).long().cpu().tolist())
            y_prob.extend(probabilities.cpu().tolist())

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    if len(y_true) != len(dataset):
        raise RuntimeError("Prediction count does not match validation size.")

    print("\n========== PROBABILITY DISTRIBUTION ==========")
    print(f"Minimum: {y_prob.min():.4f}")
    print(f"Maximum: {y_prob.max():.4f}")
    print(f"Mean:    {y_prob.mean():.4f}")
    print(f"Median:  {np.median(y_prob):.4f}")

    # Default threshold.
    default_pred = (y_prob >= 0.50).astype(int)
    default = calculate_metrics(y_true, default_pred)

    print("\n========== THRESHOLD 0.50 ==========")
    print(f"Accuracy:  {default['accuracy']:.4f}")
    print(f"Precision: {default['precision']:.4f}")
    print(f"Recall:    {default['recall']:.4f}")
    print(f"F1:        {default['f1']:.4f}")
    print("\nConfusion matrix:")
    print("                 Predicted SAFE   Predicted HARMFUL")
    print(f"Actual SAFE          {default['tn']:4d}              {default['fp']:4d}")
    print(f"Actual HARMFUL       {default['fn']:4d}              {default['tp']:4d}")

    # Threshold comparison.
    print("\n========== THRESHOLD COMPARISON ==========")
    print("Threshold | Accuracy | Precision | Recall | F1")
    print("-" * 55)

    results = []

    for threshold in THRESHOLDS:
        predictions = (y_prob >= threshold).astype(int)
        metrics = calculate_metrics(y_true, predictions)

        results.append((threshold, metrics))

        print(
            f"   {threshold:.2f}    |"
            f"  {metrics['accuracy']:.4f} |"
            f"   {metrics['precision']:.4f}  |"
            f" {metrics['recall']:.4f} |"
            f" {metrics['f1']:.4f}"
        )

    # Best threshold by validation accuracy.
    best_accuracy = max(results, key=lambda item: item[1]["accuracy"])

    # Best threshold by validation F1.
    best_f1 = max(results, key=lambda item: item[1]["f1"])

    print("\n========== BEST THRESHOLDS ==========")

    print("\nBest validation accuracy threshold:")
    print("Threshold:", best_accuracy[0])
    print("Accuracy:", round(best_accuracy[1]["accuracy"], 4))
    print("Precision:", round(best_accuracy[1]["precision"], 4))
    print("Recall:", round(best_accuracy[1]["recall"], 4))
    print("F1:", round(best_accuracy[1]["f1"], 4))

    print("\nBest validation F1 threshold:")
    print("Threshold:", best_f1[0])
    print("Accuracy:", round(best_f1[1]["accuracy"], 4))
    print("Precision:", round(best_f1[1]["precision"], 4))
    print("Recall:", round(best_f1[1]["recall"], 4))
    print("F1:", round(best_f1[1]["f1"], 4))

    print("\n========== ANALYSIS COMPLETE ==========")


if __name__ == "__main__":
    main()
