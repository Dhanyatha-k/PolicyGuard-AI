"""
CHEM - train_fusion_p1.py   (P1 controlled experiment, validation only)

Question: does replacing RoBERTa text features with CLIP text features (same embedding
space as the CLIP image features) improve text-image fusion?

Arms (same TextImageFusionModel, same hyper-parameters as Fusion V4):
    A_roberta_clipimg : roberta_text (768) + clip_image (512 zero-padded to 768, as in V4)
    B_cliptext_clipimg: clip_text (512)    + clip_image (512)

Protocol v1: train on `train` (phase-2 labels), select checkpoint by val AUROC and the
threshold by val accuracy (chem_eval.protocol). Test splits are NOT touched.
Rows without an image are excluded from train/val for both arms (26 val rows).

Saves new checkpoints only: model/checkpoints/p1_fusion_<arm>_seed<k>.pt (refuses to overwrite)

    .venv\\Scripts\\python.exe -m chem_eval.train_fusion_p1
"""

from __future__ import annotations

import copy
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from chem_eval.protocol import report_validation
from model.text_image_fusion import TextImageFusionModel

FEAT_DIR = r"E:\policy-guard-data\clip_b32_features_v1"
CKPT_DIR = os.path.join("model", "checkpoints")
SEEDS = (42, 43, 44)
CFG = dict(batch_size=64, epochs=40, lr=2e-4, weight_decay=1e-3, dropout=0.3, patience=7,
           grad_clip=1.0, label_smoothing=0.05, class_weights="balanced", projection_dim=256,
           hidden_dim=256, select_checkpoint="val_auroc", select_threshold="val_accuracy")


def pad(x, d):
    return x if x.shape[1] == d else np.concatenate([x, np.zeros((x.shape[0], d - x.shape[1]), np.float32)], 1)


def load(split, arm):
    d = torch.load(os.path.join(FEAT_DIR, f"{split}.pt"), weights_only=False)
    keep = d["has_image"].numpy().astype(bool)
    img = d["clip_image"].numpy()[keep].astype(np.float32)
    if arm == "A_roberta_clipimg":
        txt = d["roberta_text"].numpy()[keep].astype(np.float32)
        img = pad(img, 768)
    else:
        txt = d["clip_text"].numpy()[keep].astype(np.float32)
    return txt, img, d["labels"].numpy()[keep].astype(np.int64)


@torch.no_grad()
def predict(model, xt, xi):
    model.eval()
    return torch.softmax(model(torch.from_numpy(xt), torch.from_numpy(xi)), 1)[:, 1].numpy()


def run(arm, seed):
    ckpt = os.path.join(CKPT_DIR, f"p1_fusion_{arm}_seed{seed}.pt")
    if os.path.exists(ckpt):
        raise SystemExit(f"{ckpt} exists; refusing to overwrite.")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    tt, ti, ty = load("train", arm)
    vt, vi, vy = load("val", arm)
    st, si = StandardScaler().fit(tt), StandardScaler().fit(ti)   # fit on train only
    tt, ti = st.transform(tt).astype(np.float32), si.transform(ti).astype(np.float32)
    vt, vi = st.transform(vt).astype(np.float32), si.transform(vi).astype(np.float32)

    dim = tt.shape[1]
    model = TextImageFusionModel(input_dim=dim, projection_dim=256, hidden_dim=256,
                                 dropout=CFG["dropout"], num_classes=2)
    counts = np.bincount(ty, minlength=2)
    w = torch.tensor(counts.sum() / (2.0 * counts), dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=CFG["label_smoothing"])
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2, min_lr=1e-6)
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.from_numpy(tt), torch.from_numpy(ti), torch.from_numpy(ty)),
                        batch_size=CFG["batch_size"], shuffle=True, generator=g)

    best_auc, best_state, best_epoch, bad, hist = -1.0, None, 0, 0, []
    for epoch in range(1, CFG["epochs"] + 1):
        model.train()
        tot = 0.0
        for xt, xi, y in loader:
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xt, xi), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
            opt.step()
            tot += loss.item() * len(y)
        auc = roc_auc_score(vy, predict(model, vt, vi))
        sched.step(auc)
        hist.append({"epoch": epoch, "train_loss": tot / len(ty), "val_auroc": auc})
        if auc > best_auc:
            best_auc, best_state, best_epoch, bad = auc, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= CFG["patience"]:
                break

    model.load_state_dict(best_state)
    prob = predict(model, vt, vi)
    cfg = dict(CFG, arm=arm, seed=seed, best_epoch=best_epoch, features="clip_b32_features_v1",
               train_n=int(len(ty)), val_excluded_no_image=26)
    rep = report_validation(f"P1_{arm}_seed{seed}", vy, prob, cfg)
    torch.save({"model_state_dict": model.state_dict(), "input_dim": dim, "config": cfg,
                "text_scaler": (st.mean_, st.scale_), "image_scaler": (si.mean_, si.scale_),
                "val_threshold_record": rep["val_selected"], "history": hist}, ckpt)
    print(f"{arm} seed {seed}: best_epoch={best_epoch} val AUROC={rep['val_selected']['auroc']:.4f} "
          f"acc@thr{rep['val_selected']['threshold']:.2f}={rep['val_selected']['accuracy']:.4f} "
          f"acc@0.50={rep['val_at_0.50']['accuracy']:.4f}", flush=True)
    return rep


def main():
    summary = {}
    for arm in ("A_roberta_clipimg", "B_cliptext_clipimg"):
        reps = [run(arm, s) for s in SEEDS]
        a = np.array([[r["val_selected"]["auroc"], r["val_selected"]["accuracy"], r["val_at_0.50"]["accuracy"]]
                      for r in reps])
        summary[arm] = {"val_auroc_mean": a[:, 0].mean(), "val_auroc_sd": a[:, 0].std(ddof=1),
                        "val_acc_sel_mean": a[:, 1].mean(), "val_acc_sel_sd": a[:, 1].std(ddof=1),
                        "val_acc_050_mean": a[:, 2].mean(), "val_acc_050_sd": a[:, 2].std(ddof=1)}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
