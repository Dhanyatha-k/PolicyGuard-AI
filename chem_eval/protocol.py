"""
CHEM evaluation protocol v1 - shared helpers every new experiment must use.

Rules enforced here:
  * Thresholds are chosen ONLY from validation predictions (by accuracy, the target metric).
  * Metrics are always reported at the chosen threshold AND at 0.50.
  * A final test split can be scored once per experiment name; a second call is refused
    unless allow_repeat=True is passed explicitly (and the repeat is logged).
  * Every val/test evaluation is appended to CHEM_results_log.md (append-only).

This module does not train anything and never edits existing files except appending
rows to CHEM_results_log.md and the test-usage ledger in the splits folder.
"""

from __future__ import annotations

import datetime as _dt
import json
import os

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

SPLITS_DIR = r"E:\policy-guard-data\chem_splits_v1"
RESULTS_LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "CHEM_results_log.md")
TEST_LEDGER = os.path.join(SPLITS_DIR, "test_usage_ledger.json")
TEST_SPLITS = ("test_unseen", "test_seen")


def load_split(name: str, require_image: bool = False):
    """Return list of records for train / val / test_unseen / test_seen."""
    path = os.path.join(SPLITS_DIR, f"{name}.jsonl")
    with open(path, "r", encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    if require_image:
        recs = [r for r in recs if r["has_image"]]
    return recs


def compute_metrics(y_true, prob, threshold: float) -> dict:
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "auroc": float(roc_auc_score(y_true, prob)) if len(set(y_true)) == 2 else float("nan"),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
        "class_counts": {"0": int((y_true == 0).sum()), "1": int((y_true == 1).sum())},
    }


def choose_threshold_on_val(y_val, prob_val) -> dict:
    """Pick the threshold that maximises VALIDATION accuracy (ties -> closest to 0.5)."""
    grid = np.round(np.arange(0.01, 0.991, 0.01), 2)
    best = None
    for t in grid:
        m = compute_metrics(y_val, prob_val, t)
        key = (m["accuracy"], -abs(t - 0.5))
        if best is None or key > best[0]:
            best = (key, m)
    out = dict(best[1])
    out["selected_on"] = "val"
    return out


def bootstrap_ci(y_true, prob, threshold, n_boot=1000, seed=0):
    """95% bootstrap interval for accuracy and AUROC."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    accs, aucs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        yt, pb = y_true[idx], prob[idx]
        accs.append(accuracy_score(yt, (pb >= threshold).astype(int)))
        if len(set(yt)) == 2:
            aucs.append(roc_auc_score(yt, pb))
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return {"accuracy_95ci": q(accs), "auroc_95ci": q(aucs)}


def _append_log(experiment, split, config, m_sel, m_05, ci):
    new = not os.path.exists(RESULTS_LOG)
    with open(RESULTS_LOG, "a", encoding="utf-8") as f:
        if new:
            f.write("# CHEM results log (append-only)\n\n"
                    "| Date | Experiment | Split (n) | Threshold (source) | Acc | Prec | Rec | F1 | AUROC | "
                    "Acc@0.50 | Acc 95% CI | Config |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        f.write(
            f"| {_dt.date.today().isoformat()} | {experiment} | {split} ({m_sel['n']}) | "
            f"{m_sel['threshold']:.2f} ({m_sel.get('selected_on', 'val')}) | {m_sel['accuracy']:.4f} | "
            f"{m_sel['precision']:.4f} | {m_sel['recall']:.4f} | {m_sel['f1']:.4f} | {m_sel['auroc']:.4f} | "
            f"{m_05['accuracy']:.4f} | {ci['accuracy_95ci'][0]:.3f}-{ci['accuracy_95ci'][1]:.3f} | "
            f"{json.dumps(config, sort_keys=True)} |\n"
        )


def report_validation(experiment, y_val, prob_val, config) -> dict:
    """Choose the threshold on val, log val metrics, and return the threshold record."""
    m_sel = choose_threshold_on_val(y_val, prob_val)
    m_05 = compute_metrics(y_val, prob_val, 0.5)
    ci = bootstrap_ci(y_val, prob_val, m_sel["threshold"])
    _append_log(experiment, "val", config, m_sel, m_05, ci)
    return {"val_selected": m_sel, "val_at_0.50": m_05, "val_ci": ci}


def report_final_test(experiment, split, y_test, prob_test, val_threshold_record, config,
                      allow_repeat=False) -> dict:
    """Score a final test split with a threshold that MUST come from validation."""
    if split not in TEST_SPLITS:
        raise ValueError(f"{split} is not a final test split.")
    if val_threshold_record.get("selected_on") != "val":
        raise ValueError("Threshold must be selected on validation (record from choose_threshold_on_val).")

    ledger = {}
    if os.path.exists(TEST_LEDGER):
        with open(TEST_LEDGER, "r", encoding="utf-8") as f:
            ledger = json.load(f)
    key = f"{experiment}::{split}"
    if key in ledger and not allow_repeat:
        raise RuntimeError(f"{key} was already scored on {ledger[key][0]}. Test sets are scored once.")
    ledger.setdefault(key, []).append(_dt.datetime.now().isoformat(timespec="seconds"))
    with open(TEST_LEDGER, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2)

    t = val_threshold_record["threshold"]
    m_sel = compute_metrics(y_test, prob_test, t)
    m_sel["selected_on"] = "val"
    m_05 = compute_metrics(y_test, prob_test, 0.5)
    ci = bootstrap_ci(y_test, prob_test, t)
    cfg = dict(config, test_repeat=len(ledger[key]) > 1)
    _append_log(experiment, split, cfg, m_sel, m_05, ci)
    return {"test_at_val_threshold": m_sel, "test_at_0.50": m_05, "test_ci": ci}
