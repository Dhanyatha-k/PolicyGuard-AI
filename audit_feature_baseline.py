from __future__ import annotations

import glob
import os

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler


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


def load_graph_features(path: str):
    cache = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    X = []
    y = []

    for graph in cache["graphs"]:

        # Graph-level mean pooling.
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
        np.asarray(X),
        np.asarray(y),
    )


def report(
    name,
    y_true,
    probabilities,
):

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    print()
    print(name)

    print(
        f"Accuracy : "
        f"{accuracy_score(y_true, predictions):.4f}"
    )

    print(
        f"Precision: "
        f"{precision_score(y_true, predictions, zero_division=0):.4f}"
    )

    print(
        f"Recall   : "
        f"{recall_score(y_true, predictions, zero_division=0):.4f}"
    )

    print(
        f"F1       : "
        f"{f1_score(y_true, predictions, zero_division=0):.4f}"
    )

    print(
        f"AUROC    : "
        f"{roc_auc_score(y_true, probabilities):.4f}"
    )


def main():

    print("=" * 70)
    print("TEXT + IMAGE FEATURE-ONLY BASELINE")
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

    X_train, y_train = (
        load_graph_features(
            train_path
        )
    )

    X_val, y_val = (
        load_graph_features(
            val_path
        )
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

    print()
    print(
        "Scaling features..."
    )

    scaler = StandardScaler()

    X_train_scaled = (
        scaler.fit_transform(
            X_train
        )
    )

    X_val_scaled = (
        scaler.transform(
            X_val
        )
    )

    print(
        "Training logistic regression..."
    )

    classifier = LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42,
    )

    classifier.fit(
        X_train_scaled,
        y_train,
    )

    train_probabilities = (
        classifier.predict_proba(
            X_train_scaled
        )[:, 1]
    )

    val_probabilities = (
        classifier.predict_proba(
            X_val_scaled
        )[:, 1]
    )

    report(
        "TRAIN",
        y_train,
        train_probabilities,
    )

    report(
        "VALIDATION",
        y_val,
        val_probabilities,
    )

    print()
    print("=" * 70)
    print("FEATURE BASELINE COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()