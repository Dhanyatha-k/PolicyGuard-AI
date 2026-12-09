
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from model.text_image_fusion import (
    TextImageFusionModel,
    extract_text_image_features,
)


CACHE_PATH = Path(
    r"E:\policy-guard-data\chem_graph_cache_v4\dev_text_image_v4.pt"
)

CHECKPOINT_PATH = Path(
    "model/checkpoints/best_text_image_fusion.pt"
)

OUTPUT_PATH = Path(
    "model/checkpoints/text_image_fusion_v4_dev_evaluation.json"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def calculate_metrics(labels, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(np.int64)

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(
            precision_score(labels, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(labels, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(labels, predictions, zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(
            labels, predictions
        ).tolist(),
    }


def main():
    print("=" * 65)
    print("CHEM - TEXT + IMAGE FUSION V4 VALIDATION EVALUATION")
    print("=" * 65)

    if not CACHE_PATH.exists():
        raise FileNotFoundError(f"V4 cache not found: {CACHE_PATH}")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Fusion checkpoint not found: {CHECKPOINT_PATH}"
        )

    print("Device:", DEVICE)
    print("\nLoading V4 validation cache...")

    cache = torch.load(
        CACHE_PATH,
        map_location="cpu",
        weights_only=False,
    )

    graphs = cache["graphs"]

    text_features = []
    image_features = []
    labels = []

    for index, graph in enumerate(graphs):
        text_feature, image_feature = extract_text_image_features(graph)

        label = int(graph.y.view(-1)[0].item())

        if label not in (0, 1):
            raise ValueError(
                f"Invalid label {label} at graph index {index}"
            )

        text_features.append(text_feature.numpy())
        image_features.append(image_feature.numpy())
        labels.append(label)

    text_features = np.asarray(text_features, dtype=np.float32)
    image_features = np.asarray(image_features, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)

    print("Validation samples:", len(labels))
    print("Text feature shape:", text_features.shape)
    print("Image feature shape:", image_features.shape)
    print("Class distribution:", {
        int(k): int(v)
        for k, v in zip(*np.unique(labels, return_counts=True))
    })

    print("\nLoading existing fusion checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )

    model = TextImageFusionModel(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    # Use only the scaler statistics saved during original training.
    text_mean = np.asarray(
        checkpoint["text_scaler_mean"], dtype=np.float32
    )
    text_scale = np.asarray(
        checkpoint["text_scaler_scale"], dtype=np.float32
    )
    image_mean = np.asarray(
        checkpoint["image_scaler_mean"], dtype=np.float32
    )
    image_scale = np.asarray(
        checkpoint["image_scaler_scale"], dtype=np.float32
    )

    if any(x.shape != (768,) for x in (
        text_mean, text_scale, image_mean, image_scale
    )):
        raise ValueError("Checkpoint scaler dimensions are not 768.")

    if (
        np.any(text_scale == 0)
        or np.any(image_scale == 0)
    ):
        raise ValueError("Checkpoint contains zero scaler values.")

    text_features = (text_features - text_mean) / text_scale
    image_features = (image_features - image_mean) / image_scale

    print("\nRunning inference...")

    probabilities = []

    with torch.no_grad():
        for start in range(0, len(labels), 32):
            end = start + 32

            text_batch = torch.from_numpy(
                text_features[start:end]
            ).to(DEVICE)

            image_batch = torch.from_numpy(
                image_features[start:end]
            ).to(DEVICE)

            logits = model(text_batch, image_batch)

            batch_probabilities = torch.softmax(
                logits, dim=1
            )[:, 1]

            probabilities.extend(
                batch_probabilities.cpu().numpy().tolist()
            )

    probabilities = np.asarray(probabilities, dtype=np.float32)

    saved_threshold = float(checkpoint["threshold"])

    metrics_at_half = calculate_metrics(
        labels, probabilities, 0.50
    )

    metrics_at_saved_threshold = calculate_metrics(
        labels, probabilities, saved_threshold
    )

    auc = float(roc_auc_score(labels, probabilities))

    results = {
        "experiment": "Existing V3 fusion checkpoint evaluated on V4 dev",
        "checkpoint": str(CHECKPOINT_PATH),
        "validation_cache": str(CACHE_PATH),
        "sample_count": int(len(labels)),
        "checkpoint_training_best_epoch": int(
            checkpoint.get("best_epoch", 0)
        ),
        "checkpoint_original_validation_auroc": float(
            checkpoint.get("best_val_auroc", float("nan"))
        ),
        "probability_auroc_on_v4": auc,
        "metrics_at_threshold_0.50": metrics_at_half,
        "metrics_at_saved_threshold": metrics_at_saved_threshold,
        "saved_threshold": saved_threshold,
        "probability_min": float(probabilities.min()),
        "probability_max": float(probabilities.max()),
        "probability_mean": float(probabilities.mean()),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print("\n" + "=" * 65)
    print("RESULTS AT THRESHOLD 0.50")
    print("=" * 65)

    for key, value in metrics_at_half.items():
        print(f"{key}: {value}")

    print("\n" + "=" * 65)
    print("RESULTS AT ORIGINAL SAVED THRESHOLD")
    print("=" * 65)

    for key, value in metrics_at_saved_threshold.items():
        print(f"{key}: {value}")

    print("\nV4 AUROC:", round(auc, 4))
    print("Original saved threshold:", saved_threshold)

    print("\nNew results saved to:")
    print(OUTPUT_PATH)

    print("\nExisting checkpoints and caches were not modified.")


if __name__ == "__main__":
    main()
