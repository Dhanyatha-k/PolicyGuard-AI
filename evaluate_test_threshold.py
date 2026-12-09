import torch
from torch_geometric.loader import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from model.gat_model import CHEMGraphAttentionNetwork


CACHE = r"E:\policy-guard-data\chem_graph_cache\test_text_image_v3.pt"
CHECKPOINT = r"model\checkpoints\baseline_gat_lr001_dropout03.pt"

THRESHOLD = 0.17


# Load test graphs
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


# Load the frozen best model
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


# Get test probabilities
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


# Apply frozen validation threshold
predictions = [
    1 if p >= THRESHOLD else 0
    for p in probabilities
]


# Metrics
accuracy = accuracy_score(
    labels,
    predictions,
)

precision = precision_score(
    labels,
    predictions,
    zero_division=0,
)

recall = recall_score(
    labels,
    predictions,
    zero_division=0,
)

f1 = f1_score(
    labels,
    predictions,
    zero_division=0,
)

auc = roc_auc_score(
    labels,
    probabilities,
)


print()
print("===== FINAL TEST RESULTS =====")
print("Threshold:", THRESHOLD)
print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1       :", round(f1, 4))
print("AUC      :", round(auc, 4))