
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
# Paths
# --------------------------------------------------

CACHE_PATH = r"E:\policy-guard-data\chem_graph_cache\dev_text_image_v3.pt"
CHECKPOINT_PATH = os.path.join(
    "model", "checkpoints", "best_gat.pt"
)

BATCH_SIZE = 32
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# --------------------------------------------------
# Load validation cache
# --------------------------------------------------

if not os.path.isfile(CACHE_PATH):
    raise FileNotFoundError(CACHE_PATH)

cache = torch.load(
    CACHE_PATH,
    map_location="cpu",
    weights_only=False,
)

if not isinstance(cache, dict) or cache.get("cache_version") != 3:
    raise ValueError("Unexpected validation cache format.")

val_dataset = cache.get("graphs", [])

if not val_dataset:
    raise ValueError("Validation cache is empty.")

print("Validation graphs:", len(val_dataset))
print("Processed keys:", len(cache.get("processed_keys", [])))
print("Skipped keys:", len(cache.get("skipped_keys", [])))


# --------------------------------------------------
# Load saved checkpoint
# --------------------------------------------------

if not os.path.isfile(CHECKPOINT_PATH):
    raise FileNotFoundError(CHECKPOINT_PATH)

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

print("Checkpoint loaded.")
print("Checkpoint epoch:", checkpoint.get("epoch"))


# --------------------------------------------------
# Generate validation predictions
# --------------------------------------------------

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

y_true = []
y_prob = []

with torch.no_grad():
    for batch in val_loader:
        batch = batch.to(device)

        log_probs = model(
            batch.x.float(),
            batch.edge_index,
            batch.batch,
        )

        probabilities = torch.exp(log_probs)[:, 1]

        y_prob.extend(probabilities.cpu().tolist())
        y_true.extend(batch.y.view(-1).long().cpu().tolist())

print("Validation predictions:", len(y_prob))
print("Actual class counts:", {
    "safe (0)": y_true.count(0),
    "harmful (1)": y_true.count(1),
})


# --------------------------------------------------
# Metric calculation
# --------------------------------------------------

def calculate_metrics(threshold):
    predictions = [
        1 if p >= threshold else 0
        for p in y_prob
    ]

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "auc": (
            roc_auc_score(y_true, y_prob)
            if len(set(y_true)) > 1
            else float("nan")
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }


# --------------------------------------------------
# Compare known thresholds
# --------------------------------------------------

print("\n========== KNOWN THRESHOLDS ==========")

for threshold in [0.17, 0.35]:
    print(calculate_metrics(threshold))


# --------------------------------------------------
# Find best validation F1 threshold
# --------------------------------------------------

results = []

for threshold_step in range(1, 100):
    threshold = threshold_step / 100
    results.append(calculate_metrics(threshold))

best = max(results, key=lambda item: item["f1"])

# Refine around the best threshold at 0.001 intervals.
fine_results = []

start = max(0.001, best["threshold"] - 0.02)
end = min(0.999, best["threshold"] + 0.02)

threshold = start
while threshold <= end + 1e-9:
    fine_results.append(calculate_metrics(round(threshold, 3)))
    threshold += 0.001

best = max(fine_results, key=lambda item: item["f1"])

print("\n========== BEST VALIDATION THRESHOLD ==========")

for key, value in best.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")


# --------------------------------------------------
# Save comparison
# --------------------------------------------------

df = pd.DataFrame(results)
df.to_csv("validation_threshold_scan.csv", index=False)

fine_df = pd.DataFrame(fine_results)
fine_df.to_csv("validation_threshold_refined.csv", index=False)

print("\nSaved:")
print("validation_threshold_scan.csv")
print("validation_threshold_refined.csv")
print("\nValidation evaluation completed. No training performed.")
