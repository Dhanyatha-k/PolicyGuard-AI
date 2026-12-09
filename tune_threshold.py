import torch
from torch_geometric.loader import DataLoader
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
)

from model.gat_model import CHEMGraphAttentionNetwork


CACHE = r"E:\policy-guard-data\chem_graph_cache\dev_text_image_v3.pt"
CHECKPOINT = r"model\checkpoints\baseline_gat_lr001_dropout03.pt"


# ---------------------------------------------------------------------
# Load validation graphs
# ---------------------------------------------------------------------

data = torch.load(
    CACHE,
    map_location="cpu",
    weights_only=False,
)

loader = DataLoader(
    data["graphs"],
    batch_size=32,
    shuffle=False,
)


# ---------------------------------------------------------------------
# Load trained model
# ---------------------------------------------------------------------

model = CHEMGraphAttentionNetwork(
    dropout=0.3
)

checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=False,
)

model.load_state_dict(
    checkpoint["state_dict"]
)

model.eval()


# ---------------------------------------------------------------------
# Get validation probabilities
# ---------------------------------------------------------------------

probabilities = []
labels = []

with torch.no_grad():

    for batch in loader:

        output = model(
            batch.x.float(),
            batch.edge_index,
            batch.batch,
        )

        harmful_probability = torch.exp(
            output
        )[:, 1]

        probabilities.extend(
            harmful_probability.tolist()
        )

        labels.extend(
            batch.y.view(-1).tolist()
        )


# ---------------------------------------------------------------------
# Search thresholds
# ---------------------------------------------------------------------

best_threshold = 0.5
best_f1 = -1.0
best_metrics = None

for threshold in [
    i / 100
    for i in range(10, 91)
]:

    predictions = [
        1 if p >= threshold else 0
        for p in probabilities
    ]

    f1 = f1_score(
        labels,
        predictions,
        zero_division=0,
    )

    if f1 > best_f1:

        best_f1 = f1
        best_threshold = threshold

        best_metrics = {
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
            "f1": f1,
        }


# ---------------------------------------------------------------------
# Print result
# ---------------------------------------------------------------------

print()
print("===== VALIDATION THRESHOLD =====")
print(
    "Best threshold:",
    round(best_threshold, 2),
)

print(
    "Validation accuracy:",
    round(
        best_metrics["accuracy"],
        4,
    ),
)

print(
    "Validation precision:",
    round(
        best_metrics["precision"],
        4,
    ),
)

print(
    "Validation recall:",
    round(
        best_metrics["recall"],
        4,
    ),
)

print(
    "Validation F1:",
    round(
        best_metrics["f1"],
        4,
    ),
)