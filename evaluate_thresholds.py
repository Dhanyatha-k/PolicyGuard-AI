
import os
import torch
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from torch_geometric.loader import DataLoader

from model.gat_model import CHEMGraphAttentionNetwork


# --------------------------------------------------
# Paths and settings
# --------------------------------------------------

CACHE_PATH = r"E:\policy-guard-data\chem_graph_cache\test_text_image_v3.pt"
CHECKPOINT_PATH = os.path.join(
    "model", "checkpoints", "best_gat.pt"
)

BATCH_SIZE = 32
THRESHOLDS = [0.17, 0.35]

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# --------------------------------------------------
# Load existing test graph cache
# --------------------------------------------------

if not os.path.isfile(CACHE_PATH):
    raise FileNotFoundError(
        f"Test graph cache not found: {CACHE_PATH}"
    )

cache = torch.load(
    CACHE_PATH,
    map_location="cpu",
    weights_only=False,
)

if not isinstance(cache, dict):
    raise ValueError("Unexpected cache format.")

if cache.get("cache_version") != 3:
    raise ValueError("Cache version is not 3.")

test_dataset = cache.get("graphs", [])

if not test_dataset:
    raise ValueError("Test graph cache is empty.")

print("Test graphs loaded:", len(test_dataset))
print("Processed keys:", len(cache.get("processed_keys", [])))
print("Skipped keys:", len(cache.get("skipped_keys", [])))


# --------------------------------------------------
# Load existing trained checkpoint
# --------------------------------------------------

if not os.path.isfile(CHECKPOINT_PATH):
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT_PATH}"
    )

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False,
)

model = CHEMGraphAttentionNetwork(
    dropout=0.3
).to(device)

model.load_state_dict(checkpoint["state_dict"])
model.eval()

print("Checkpoint loaded:", CHECKPOINT_PATH)

if "epoch" in checkpoint:
    print("Best checkpoint epoch:", checkpoint["epoch"])

if "val_f1" in checkpoint:
    print("Saved validation F1:", checkpoint["val_f1"])


# --------------------------------------------------
# Generate predictions (no training)
# --------------------------------------------------

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

y_true = []
y_prob = []

with torch.no_grad():
    for batch in test_loader:
        batch = batch.to(device)

        log_probs = model(
            batch.x.float(),
            batch.edge_index,
            batch.batch,
        )

        probabilities = torch.exp(log_probs)[:, 1]

        y_prob.extend(probabilities.cpu().tolist())
        y_true.extend(batch.y.view(-1).long().cpu().tolist())


if len(y_true) != len(y_prob):
    raise RuntimeError("Prediction and label counts do not match.")

print("Predictions generated:", len(y_prob))
print("Actual class counts:", {
    "safe (0)": y_true.count(0),
    "harmful (1)": y_true.count(1),
})


# --------------------------------------------------
# Evaluate both thresholds
# --------------------------------------------------

results = []

for threshold in THRESHOLDS:
    y_pred = [
        1 if probability >= threshold else 0
        for probability in y_prob
    ]

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    auc = (
        roc_auc_score(y_true, y_prob)
        if len(set(y_true)) > 1
        else float("nan")
    )

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "AUROC": auc,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Predicted harmful": sum(y_pred),
    })


# --------------------------------------------------
# Display and save results
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n========== THRESHOLD COMPARISON ==========")
print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

output_path = "threshold_comparison.csv"
results_df.to_csv(output_path, index=False)

print("\nResults saved to:", output_path)
print("Evaluation completed. No training was performed.")
