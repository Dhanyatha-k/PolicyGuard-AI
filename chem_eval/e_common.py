"""
CHEM - e_common.py  : shared code for experiments E1 (SupCon + regularisation) and E2 (gated ALIGN).

* Reads only clip_l14_features_v1 train/val and chem_splits_v1 train/val. NEVER test splits.
* AlignNet reproduces the P3 ALIGN head exactly (same layers and defaults) and optionally adds
  (a) a supervised-contrastive projection head (E1) and (b) gated unimodal residuals (E2).
  With supcon_weight=0, noise=0, gated=False it is the original P3 ALIGN model.
* 5-fold stratified CV inside TRAIN for configuration selection (out-of-fold predictions).
* Calibration (ECE, Brier), identity-word analysis, paired bootstrap + McNemar vs baseline.
"""

from __future__ import annotations

import copy
import json
import os
import random
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

from chem_eval.protocol import choose_threshold_on_val, compute_metrics, load_split

FEAT = r"E:\policy-guard-data\clip_l14_features_v1"
CK = os.path.join("model", "checkpoints")

BASE = dict(proj_dim=1024, pre_dim=512, pre_layers=2, drop_in=0.2, drop_pre=0.4, lr=1e-4,
            weight_decay=1e-4, batch_size=64, epochs=30, patience=7, grad_clip=1.0,
            supcon_weight=0.0, temperature=0.1, supcon_dim=128, noise=0.0, gated=False,
            image_residual_only=False)

IDENTITY = re.compile(r"\b(jew|jews|jewish|muslim|muslims|islam|islamic|gay|gays|lesbian|trans|transgender|"
                      r"black|blacks|white|whites|asian|asians|mexican|mexicans|african|arab|arabs|christian|"
                      r"immigrant|immigrants|refugee|refugees|women|woman|girl|girls|nigga|negro)\b", re.I)


# ----------------------------------------------------------------------------------------- data
def load_train_val():
    tr = torch.load(os.path.join(FEAT, "train.pt"), weights_only=False)
    va = torch.load(os.path.join(FEAT, "val.pt"), weights_only=False)
    keep = va["has_image"].numpy().astype(bool)
    val_recs = [r for r in load_split("val") if r["has_image"]]
    train_recs = load_split("train")
    assert [r["id"] for r in val_recs] == [i for i, k in zip(va["ids"], keep) if k]
    assert [r["id"] for r in train_recs] == tr["ids"]
    return {
        "tt": tr["clip_text"].float(), "ti": tr["clip_image"].float(), "ty": tr["labels"].numpy(),
        "vt": va["clip_text"][keep].float(), "vi": va["clip_image"][keep].float(), "vy": va["labels"].numpy()[keep],
        "v_dev_seen": np.array([r["source"] == "dev_seen" for r in val_recs]),
        "v_text": [r["text"] for r in val_recs], "t_text": [r["text"] for r in train_recs],
        "v_ids": [r["id"] for r in val_recs],
    }


# ---------------------------------------------------------------------------------------- model
class AlignNet(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["proj_dim"]
        self.c = c
        self.pt = nn.Sequential(nn.Linear(768, d), nn.Dropout(c["drop_in"]))
        self.pi = nn.Sequential(nn.Linear(768, d), nn.Dropout(c["drop_in"]))
        fused_dim = d
        if c["gated"]:
            # gates decide how much unimodal evidence to pass alongside the ALIGN product
            self.gate = nn.Sequential(nn.Linear(3 * d, d if c["image_residual_only"] else 2 * d), nn.Sigmoid())
            fused_dim = d + (d if c["image_residual_only"] else 2 * d)
        layers, h = [], fused_dim
        for _ in range(c["pre_layers"]):
            layers += [nn.Linear(h, c["pre_dim"]), nn.ReLU(), nn.Dropout(c["drop_pre"])]
            h = c["pre_dim"]
        self.pre = nn.Sequential(*layers)
        self.out = nn.Linear(h, 1)
        if c["supcon_weight"] > 0:
            self.sc = nn.Sequential(nn.Linear(c["pre_dim"], c["pre_dim"]), nn.ReLU(), nn.Linear(c["pre_dim"], c["supcon_dim"]))

    def forward(self, t, i, return_emb=False):
        t = F.normalize(self.pt(t), dim=-1)
        i = F.normalize(self.pi(i), dim=-1)
        x = t * i
        if self.c["gated"]:
            g = self.gate(torch.cat([t, i, x], -1))
            if self.c["image_residual_only"]:
                x = torch.cat([x, g * i], -1)
            else:
                d = t.shape[1]
                x = torch.cat([x, g[:, :d] * t, g[:, d:] * i], -1)
        h = self.pre(x)
        logit = self.out(h).squeeze(-1)
        return (logit, h) if return_emb else logit


def supcon_loss(z, y, tau):
    z = F.normalize(z, dim=-1)
    sim = z @ z.t() / tau
    n = z.shape[0]
    eye = torch.eye(n, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (y.unsqueeze(0) == y.unsqueeze(1)) & ~eye
    cnt = pos.sum(1)
    valid = cnt > 0
    mean_lp = (log_prob * pos).sum(1)[valid] / cnt[valid]
    return -mean_lp.mean()


@torch.no_grad()
def predict(model, t, i):
    model.eval()
    return torch.sigmoid(model(t, i)).numpy()


def train_model(c, seed, tt, ti, ty, mt, mi, my):
    """Train on (tt,ti,ty); early-stop / pick checkpoint by AUROC on the monitor set (mt,mi,my)."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = AlignNet(c)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    bce = nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(tt, ti, torch.as_tensor(ty).float()), batch_size=c["batch_size"],
                        shuffle=True, generator=g)
    best, state, best_ep, bad, hist = -1.0, None, 0, 0, []
    for ep in range(1, c["epochs"] + 1):
        model.train()
        for a, b, y in loader:
            if c["noise"] > 0:
                a = F.normalize(a + c["noise"] * torch.randn_like(a), dim=-1)
                b = F.normalize(b + c["noise"] * torch.randn_like(b), dim=-1)
            opt.zero_grad(set_to_none=True)
            if c["supcon_weight"] > 0:
                logit, h = model(a, b, return_emb=True)
                loss = bce(logit, y) + c["supcon_weight"] * supcon_loss(model.sc(h), y.long(), c["temperature"])
            else:
                loss = bce(model(a, b), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"])
            opt.step()
        auc = roc_auc_score(my, predict(model, mt, mi))
        hist.append(auc)
        if auc > best:
            best, state, best_ep, bad = auc, copy.deepcopy(model.state_dict()), ep, 0
        else:
            bad += 1
            if bad >= c["patience"]:
                break
    model.load_state_dict(state)
    return model, best_ep, hist


# ------------------------------------------------------------------------------------- metrics
def calibration(y, p, bins=10):
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    ece, table = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
            table.append([round(lo, 1), int(m.sum()), round(float(p[m].mean()), 3), round(float(y[m].mean()), 3)])
    return {"ece": float(ece), "brier": float(np.mean((p - y) ** 2)), "bins[lo,n,mean_p,frac_harmful]": table}


def full_report(y, p, thr, mask_dev_seen):
    out = {}
    for name, m in (("val614", np.ones_like(y, bool)), ("dev_seen500", mask_dev_seen)):
        mm = compute_metrics(y[m], p[m], thr)
        mm["acc@0.50"] = compute_metrics(y[m], p[m], 0.5)["accuracy"]
        mm["calibration"] = calibration(y[m], p[m])
        out[name] = mm
    return out


def identity_analysis(y, p, thr, texts):
    has = np.array([bool(IDENTITY.search(t)) for t in texts])
    pred = (p >= thr).astype(int)
    res = {}
    for name, m in (("with_identity_word", has), ("without", ~has)):
        safe = m & (y == 0)
        harm = m & (y == 1)
        res[name] = {"n": int(m.sum()), "acc": float((pred[m] == y[m]).mean()),
                     "false_positive_rate": float(pred[safe].mean()) if safe.any() else None,
                     "false_negative_rate": float(1 - pred[harm].mean()) if harm.any() else None}
    return res


def compare(y, p_new, t_new, p_base, t_base, n_boot=2000, seed=0):
    """Paired bootstrap on accuracy and AUROC differences + exact McNemar on discordant pairs."""
    rng = np.random.default_rng(seed)
    a_new = (p_new >= t_new).astype(int) == y
    a_base = (p_base >= t_base).astype(int) == y
    dacc, dauc = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        dacc.append(a_new[idx].mean() - a_base[idx].mean())
        if len(set(y[idx])) == 2:
            dauc.append(roc_auc_score(y[idx], p_new[idx]) - roc_auc_score(y[idx], p_base[idx]))
    b = int((a_new & ~a_base).sum()); c = int((~a_new & a_base).sum())
    pval = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"acc_diff": float(a_new.mean() - a_base.mean()), "acc_diff_95ci": np.percentile(dacc, [2.5, 97.5]).tolist(),
            "auroc_diff": float(roc_auc_score(y, p_new) - roc_auc_score(y, p_base)),
            "auroc_diff_95ci": np.percentile(dauc, [2.5, 97.5]).tolist(),
            "mcnemar_new_right_base_wrong": b, "mcnemar_base_right_new_wrong": c, "mcnemar_p": float(pval)}


# ------------------------------------------------------------------------------------------- CV
def cross_validate(c, d, folds=5, seed=0):
    """Out-of-fold predictions on TRAIN. Returns OOF accuracy at the OOF-accuracy-optimal threshold,
    OOF accuracy at 0.50, OOF AUROC, per-fold metrics."""
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(d["ty"]))
    per_fold = []
    for k, (a, b) in enumerate(skf.split(np.zeros(len(d["ty"])), d["ty"])):
        model, ep, _ = train_model(c, 42 + k, d["tt"][a], d["ti"][a], d["ty"][a], d["tt"][b], d["ti"][b], d["ty"][b])
        p = predict(model, d["tt"][b], d["ti"][b])
        oof[b] = p
        t = choose_threshold_on_val(d["ty"][b], p)
        per_fold.append({"fold": k, "best_epoch": ep, "auroc": float(roc_auc_score(d["ty"][b], p)),
                         "acc@fold_thr": t["accuracy"], "acc@0.50": compute_metrics(d["ty"][b], p, 0.5)["accuracy"]})
    t = choose_threshold_on_val(d["ty"], oof)
    return {"oof_auroc": float(roc_auc_score(d["ty"], oof)), "oof_acc": t["accuracy"], "oof_thr": t["threshold"],
            "oof_acc@0.50": compute_metrics(d["ty"], oof, 0.5)["accuracy"],
            "oof_ece": calibration(d["ty"], oof)["ece"], "folds": per_fold}, oof


def baseline_val_probs():
    ps = [np.asarray(torch.load(os.path.join(CK, f"p3_hateclipper_align_seed{s}.pt"), weights_only=False)["val_prob"])
          for s in (42, 43, 44)]
    return ps


def dump(path, obj):
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; refusing to overwrite.")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
