from __future__ import annotations

import os
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from torch_geometric.loader import DataLoader

from model.gat_model import CHEMGraphAttentionNetwork


CACHE = r"E:\policy-guard-data\chem_video_graph_cache\train_video_ccg_v1.pt"

LEARNING_RATE = 0.001
WEIGHT_DECAY = 5e-4
DROPOUT = 0.3

EPOCHS = 20
BATCH_SIZE = 8
RANDOM_STATE = 42


def main():

    print("=" * 70)
    print("CHEM VIDEO DIAGNOSTIC")
    print("=" * 70)

    # --------------------------------------------------------------- #
    # Load cached graphs
    # --------------------------------------------------------------- #

    data = torch.load(
        CACHE,
        map_location="cpu",
        weights_only=False,
    )

    graphs = data["graphs"]

    print(
        f"Cached graphs: {len(graphs)}"
    )

    labels = [
        int(g.y.view(-1)[0])
        for g in graphs
    ]

    normal = labels.count(0)
    anomaly = labels.count(1)

    print(
        f"Normal: {normal}"
    )

    print(
        f"Anomaly: {anomaly}"
    )

    # --------------------------------------------------------------- #
    # Stratified split
    # --------------------------------------------------------------- #

    indices = list(
        range(len(graphs))
    )

    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.20,
        stratify=labels,
        random_state=RANDOM_STATE,
    )

    train_graphs = [
        graphs[i]
        for i in train_idx
    ]

    val_graphs = [
        graphs[i]
        for i in val_idx
    ]

    train_labels = [
        int(g.y.view(-1)[0])
        for g in train_graphs
    ]

    val_labels = [
        int(g.y.view(-1)[0])
        for g in val_graphs
    ]

    print()
    print("SPLIT")
    print(
        f"Train: {len(train_graphs)} "
        f"normal={train_labels.count(0)} "
        f"anomaly={train_labels.count(1)}"
    )

    print(
        f"Val:   {len(val_graphs)} "
        f"normal={val_labels.count(0)} "
        f"anomaly={val_labels.count(1)}"
    )

    # --------------------------------------------------------------- #
    # DataLoaders
    # --------------------------------------------------------------- #

    train_loader = DataLoader(
        train_graphs,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_graphs,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    # --------------------------------------------------------------- #
    # Model
    # --------------------------------------------------------------- #

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"Device: {device}"
    )

    model = CHEMGraphAttentionNetwork(
        dropout=DROPOUT
    ).to(
        device
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    criterion = nn.NLLLoss()

    best_f1 = -1.0
    best_state = None
    best_epoch = 0

    # --------------------------------------------------------------- #
    # Training
    # --------------------------------------------------------------- #

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        model.train()

        total_loss = 0.0
        batches = 0

        for batch in train_loader:

            batch = batch.to(
                device
            )

            optimizer.zero_grad()

            output = model(
                batch.x.float(),
                batch.edge_index,
                batch.batch,
            )

            target = batch.y.view(
                -1
            ).long()

            loss = criterion(
                output,
                target,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
            )

            optimizer.step()

            total_loss += float(
                loss.item()
            )

            batches += 1

        train_loss = (
            total_loss
            / max(batches, 1)
        )

        # ----------------------------------------------------------- #
        # Validation
        # ----------------------------------------------------------- #

        model.eval()

        probabilities = []
        targets = []

        val_loss_total = 0.0
        val_batches = 0

        with torch.no_grad():

            for batch in val_loader:

                batch = batch.to(
                    device
                )

                output = model(
                    batch.x.float(),
                    batch.edge_index,
                    batch.batch,
                )

                target = batch.y.view(
                    -1
                ).long()

                loss = criterion(
                    output,
                    target,
                )

                val_loss_total += float(
                    loss.item()
                )

                val_batches += 1

                prob = torch.exp(
                    output
                )[:, 1]

                probabilities.extend(
                    prob.cpu().tolist()
                )

                targets.extend(
                    target.cpu().tolist()
                )

        val_loss = (
            val_loss_total
            / max(
                val_batches,
                1,
            )
        )

        predictions = [
            1 if p >= 0.5 else 0
            for p in probabilities
        ]

        accuracy = accuracy_score(
            targets,
            predictions,
        )

        precision = precision_score(
            targets,
            predictions,
            zero_division=0,
        )

        recall = recall_score(
            targets,
            predictions,
            zero_division=0,
        )

        f1 = f1_score(
            targets,
            predictions,
            zero_division=0,
        )

        auc = roc_auc_score(
            targets,
            probabilities,
        )

        print(
            f"epoch {epoch:2d}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_acc={accuracy:.4f} | "
            f"val_precision={precision:.4f} | "
            f"val_recall={recall:.4f} | "
            f"val_f1={f1:.4f} | "
            f"val_auc={auc:.4f}"
        )

        if f1 > best_f1:

            best_f1 = f1
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    # --------------------------------------------------------------- #
    # Final diagnostic
    # --------------------------------------------------------------- #

    print()
    print("=" * 70)
    print("DIAGNOSTIC RESULT")
    print("=" * 70)

    print(
        f"Best epoch: {best_epoch}"
    )

    print(
        f"Best validation F1: {best_f1:.4f}"
    )

    if best_state is not None:

        model.load_state_dict(
            best_state
        )

    print()
    print(
        "The cached video graphs were "
        "successfully trained and evaluated."
    )


if __name__ == "__main__":
    main()