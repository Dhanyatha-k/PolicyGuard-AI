"""
CHEM - train_hateclipper_p3.py  (Hate-CLIPper-style fusion head on CLIP ViT-L/14 features)

Head (after Kumar & Nandakumar 2022, "Hate-CLIPper"):
    text  -> Linear(768, d) -> Dropout          image -> Linear(768, d) -> Dropout
    cross : outer product p_t (x) p_i  -> flatten (d*d)     [feature interaction matrix]
    align : elementwise product p_t * p_i  (d)
    -> [Linear -> ReLU -> Dropout] x n_pre -> Linear(., 1)   (BCE loss)

Inputs are the raw L2-normalised CLIP embeddings (no scaler), as in the paper.
Variants: cross (d=64 -> 4096 interactions) and align (d=1024). 3 seeds each.
Seed ensemble: mean of the 3 seeds' validation probabilities per variant.

Protocol v1: train on `train`, checkpoint by val AUROC, threshold by val accuracy.
has_image=False rows excluded. Test splits are NOT read.
New files only: model/checkpoints/p3_hateclipper_<variant>_seed<k>.pt (refuses to overwrite).

    .venv\\Scripts\\python.exe -m chem_eval.train_hateclipper_p3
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
from torch.utils.data import DataLoader, TensorDataset

from chem_eval.protocol import report_validation

FEAT_DIR = r"E:\policy-guard-data\clip_l14_features_v1"
CKPT_DIR = os.path.join("model", "checkpoints")
SEEDS = (42, 43, 44)
VARIANTS = {"cross": dict(proj_dim=64), "align": dict(proj_dim=1024)}
CFG = dict(batch_size=64, epochs=30, lr=1e-4, weight_decay=1e-4, drop_in=0.2, drop_pre=0.4,
           pre_layers=2, pre_dim=512, patience=7, grad_clip=1.0, loss="BCE (unweighted)",
           select_checkpoint="val_auroc", select_threshold="val_accuracy", inputs="raw L2-normalised")


class HateClipperHead(nn.Module):
    def __init__(self, fusion, proj_dim, pre_dim, pre_layers, drop_in, drop_pre):
        super().__init__()
        self.fusion = fusion
        self.pt = nn.Sequential(nn.Linear(768, proj_dim), nn.Dropout(drop_in))
        self.pi = nn.Sequential(nn.Linear(768, proj_dim), nn.Dropout(drop_in))
        d = proj_dim * proj_dim if fusion == "cross" else proj_dim
        layers = []
        for _ in range(pre_layers):
            layers += [nn.Linear(d, pre_dim), nn.ReLU(), nn.Dropout(drop_pre)]
            d = pre_dim
        self.pre = nn.Sequential(*layers)
        self.out = nn.Linear(d, 1)

    def forward(self, t, i):
        t, i = self.pt(t), self.pi(i)
        t = nn.functional.normalize(t, dim=-1)
        i = nn.functional.normalize(i, dim=-1)
        if self.fusion == "cross":
            x = torch.bmm(t.unsqueeze(2), i.unsqueeze(1)).flatten(1)
        else:
            x = t * i
        return self.out(self.pre(x)).squeeze(-1)


def load(split):
    if split not in ("train", "val"):
        raise ValueError("P3 reads train and val only.")
    d = torch.load(os.path.join(FEAT_DIR, f"{split}.pt"), weights_only=False)
    keep = d["has_image"].numpy().astype(bool)
    return (torch.from_numpy(d["clip_text"].numpy()[keep]).float(),
            torch.from_numpy(d["clip_image"].numpy()[keep]).float(),
            d["labels"].numpy()[keep].astype(np.int64), int((~keep).sum()))


@torch.no_grad()
def predict(model, t, i):
    model.eval()
    return torch.sigmoid(model(t, i)).numpy()


def run(variant, seed, data):
    ckpt = os.path.join(CKPT_DIR, f"p3_hateclipper_{variant}_seed{seed}.pt")
    if os.path.exists(ckpt):
        raise SystemExit(f"{ckpt} exists; refusing to overwrite.")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    (tt, ti, ty, tx), (vt, vi, vy, vx) = data

    model = HateClipperHead(variant, VARIANTS[variant]["proj_dim"], CFG["pre_dim"], CFG["pre_layers"],
                            CFG["drop_in"], CFG["drop_pre"])
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    crit = nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(tt, ti, torch.from_numpy(ty).float()),
                        batch_size=CFG["batch_size"], shuffle=True, generator=g)

    best_auc, best_state, best_epoch, bad, hist = -1.0, None, 0, 0, []
    for epoch in range(1, CFG["epochs"] + 1):
        model.train()
        tot = 0.0
        for a, b, y in loader:
            opt.zero_grad(set_to_none=True)
            loss = crit(model(a, b), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
            opt.step()
            tot += loss.item() * len(y)
        auc = roc_auc_score(vy, predict(model, vt, vi))
        hist.append({"epoch": epoch, "train_loss": tot / len(ty), "val_auroc": auc})
        if auc > best_auc:
            best_auc, best_state, best_epoch, bad = auc, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= CFG["patience"]:
                break

    model.load_state_dict(best_state)
    prob = predict(model, vt, vi)
    cfg = dict(CFG, variant=variant, proj_dim=VARIANTS[variant]["proj_dim"], seed=seed, best_epoch=best_epoch,
               features="clip_l14_features_v1", train_n=int(len(ty)), val_excluded_no_image=vx,
               params=sum(p.numel() for p in model.parameters()))
    rep = report_validation(f"P3_hateclipper_{variant}_seed{seed}", vy, prob, cfg)
    torch.save({"model_state_dict": model.state_dict(), "config": cfg, "val_prob": prob,
                "val_threshold_record": rep["val_selected"], "history": hist}, ckpt)
    print(f"{variant} seed {seed}: best_epoch={best_epoch} params={cfg['params']:,} "
          f"val AUROC={rep['val_selected']['auroc']:.4f} acc@thr{rep['val_selected']['threshold']:.2f}="
          f"{rep['val_selected']['accuracy']:.4f} acc@0.50={rep['val_at_0.50']['accuracy']:.4f}", flush=True)
    return rep, prob


def main():
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    data = (load("train"), load("val"))
    vy = data[1][2]
    summary = {}
    for variant in VARIANTS:
        out = [run(variant, s, data) for s in SEEDS]
        a = np.array([[r["val_selected"]["auroc"], r["val_selected"]["accuracy"], r["val_at_0.50"]["accuracy"]]
                      for r, _ in out])
        ens_prob = np.mean([p for _, p in out], axis=0)
        ens = report_validation(f"P3_hateclipper_{variant}_ENSEMBLE3", vy, ens_prob,
                                dict(CFG, variant=variant, ensemble="mean prob of seeds 42,43,44"))
        summary[variant] = {
            "seeds_auroc_mean": a[:, 0].mean(), "seeds_auroc_sd": a[:, 0].std(ddof=1),
            "seeds_acc_sel_mean": a[:, 1].mean(), "seeds_acc_sel_sd": a[:, 1].std(ddof=1),
            "seeds_acc_050_mean": a[:, 2].mean(),
            "ensemble_auroc": ens["val_selected"]["auroc"], "ensemble_acc_sel": ens["val_selected"]["accuracy"],
            "ensemble_threshold": ens["val_selected"]["threshold"], "ensemble_acc_050": ens["val_at_0.50"]["accuracy"],
            "ensemble_acc_ci": ens["val_ci"]["accuracy_95ci"],
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
