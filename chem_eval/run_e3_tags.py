"""
CHEM - run_e3_tags.py   (E3a: ALIGN+tags - CLIP zero-shot entity tags added to a NEW ALIGN-style head)

Tags: cosine similarity between each meme's CACHED CLIP ViT-L/14 image embedding and the CLIP
text embedding of a fixed prompt list (TAGS below). Only the prompts are encoded. The cached
features are only read. Tag vectors are standardised with TRAIN mean/std.

Model: AlignNet from e_common (identical to the original ALIGN) + a tag branch:
       fused = [ t*i , ReLU(Dropout(W_tag · tags)) ]   (tag branch dim 64)

Feature-set decision (TRAIN only, fixed rule): 5-fold CV OOF accuracy (ties by AUROC) between
   A_all_tags        : all tag groups
   B_no_identity     : all tags EXCEPT the protected-identity group
Both final variants are trained (3 seeds) and reported on val so the bias question can be seen,
but the variant named "selected" is the one chosen by CV.

Bias checks: identity-word FP/FN rates; FP rate on memes whose image strongly matches an identity
tag; train label correlation of each identity tag; and an ablation that neutralises the identity
tags at inference (set to the train mean) to measure how much predictions rely on them.

Frozen ALIGN is only READ (saved val probabilities). Test splits are never read.
Outputs (new, refuse to overwrite): E:/policy-guard-data/e3_tags_v1/ and
model/checkpoints/e3_alignplus_tags/ (checkpoints, config, CV, results, log, code copy).

    .venv\\Scripts\\python.exe -m chem_eval.run_e3_tags
"""

from __future__ import annotations

import copy
import json
import os
import random
import shutil
import sys
import time

import clip
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

from chem_eval import e_common as E
from chem_eval.protocol import _append_log, bootstrap_ci, choose_threshold_on_val, compute_metrics, report_validation

TAG_DIR = r"E:\policy-guard-data\e3_tags_v1"
OUT = os.path.join(E.CK, "e3_alignplus_tags")

TAGS = {
    "identity": [  # protected identity concepts (race, religion, gender, sexuality, disability, nationality)
        "a black man", "a black woman", "a white man", "an asian person", "a middle eastern man",
        "a mexican person", "an african tribe", "an indian person", "a jewish man wearing a kippah",
        "an orthodox jewish man", "a muslim man", "a woman wearing a hijab", "a woman wearing a burqa",
        "a mosque", "a synagogue", "a christian church", "a priest", "a nun", "a gay couple",
        "a rainbow pride flag", "a transgender woman", "a drag queen", "a person in a wheelchair",
        "a person with down syndrome", "a blind person", "an old woman", "a refugee camp",
        "immigrants crossing a border",
    ],
    "hate_symbols": [
        "a swastika", "a nazi soldier", "adolf hitler", "a ku klux klan hood", "a confederate flag",
        "a burning cross", "a noose", "a concentration camp", "a gas chamber", "an isis flag",
    ],
    "animals": ["a monkey", "a gorilla", "a chimpanzee", "a pig", "a dog", "a goat", "a camel", "a cockroach",
                "a rat"],
    "objects_scenes": [
        "a gun", "a rifle", "a knife", "a bomb", "an explosion", "a terrorist", "a burning building",
        "a plane crashing into a building", "a dishwasher", "a kitchen", "a sandwich", "an oven",
        "fried chicken", "a watermelon", "a prison cell", "handcuffs", "money", "a toilet",
        "a dead body", "a crying child",
    ],
}
GROUP_ORDER = ["identity", "hate_symbols", "animals", "objects_scenes"]
PROMPT = "a photo of {}"
VARIANTS = {"A_all_tags": GROUP_ORDER, "B_no_identity": ["hate_symbols", "animals", "objects_scenes"]}
TAG_DIM = 64
TAG_DROP = 0.3


class AlignTags(nn.Module):
    def __init__(self, c, n_tags):
        super().__init__()
        base = E.AlignNet(dict(c, pre_layers=0))  # reuse projections (pre built below)
        self.pt, self.pi = base.pt, base.pi
        self.tag = nn.Sequential(nn.Linear(n_tags, TAG_DIM), nn.ReLU(), nn.Dropout(TAG_DROP))
        layers, h = [], c["proj_dim"] + TAG_DIM
        for _ in range(c["pre_layers"]):
            layers += [nn.Linear(h, c["pre_dim"]), nn.ReLU(), nn.Dropout(c["drop_pre"])]
            h = c["pre_dim"]
        self.pre = nn.Sequential(*layers)
        self.out = nn.Linear(h, 1)

    def forward(self, t, i, g):
        t = F.normalize(self.pt(t), dim=-1)
        i = F.normalize(self.pi(i), dim=-1)
        return self.out(self.pre(torch.cat([t * i, self.tag(g)], -1))).squeeze(-1)


@torch.no_grad()
def predict(model, t, i, g):
    model.eval()
    return torch.sigmoid(model(t, i, g)).numpy()


def train(c, seed, tt, ti, tg, ty, mt, mi, mg, my):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = AlignTags(c, tg.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    bce = nn.BCEWithLogitsLoss()
    loader = DataLoader(TensorDataset(tt, ti, tg, torch.as_tensor(ty).float()), batch_size=c["batch_size"],
                        shuffle=True, generator=torch.Generator().manual_seed(seed))
    best, state, best_ep, bad = -1.0, None, 0, 0
    for ep in range(1, c["epochs"] + 1):
        model.train()
        for a, b, g, y in loader:
            opt.zero_grad(set_to_none=True)
            loss = bce(model(a, b, g), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"])
            opt.step()
        auc = roc_auc_score(my, predict(model, mt, mi, mg))
        if auc > best:
            best, state, best_ep, bad = auc, copy.deepcopy(model.state_dict()), ep, 0
        else:
            bad += 1
            if bad >= c["patience"]:
                break
    model.load_state_dict(state)
    return model, best_ep


def compute_tags():
    """Tag similarities for train and val (read-only use of the image cache)."""
    os.makedirs(TAG_DIR, exist_ok=False)
    model, _ = clip.load("ViT-L/14", device="cpu")
    names = [t for g in GROUP_ORDER for t in TAGS[g]]
    groups = [g for g in GROUP_ORDER for _ in TAGS[g]]
    with torch.no_grad():
        pe = model.encode_text(clip.tokenize([PROMPT.format(n) for n in names])).float()
        pe = pe / pe.norm(dim=-1, keepdim=True)
    out = {"names": names, "groups": groups, "prompt": PROMPT}
    for split in ("train", "val"):
        d = torch.load(os.path.join(E.FEAT, f"{split}.pt"), weights_only=False)
        out[split] = {"ids": d["ids"], "sim": (d["clip_image"].float() @ pe.t()).numpy(),
                      "has_image": d["has_image"].numpy()}
    torch.save(out, os.path.join(TAG_DIR, "tags_train_val.pt"))
    with open(os.path.join(TAG_DIR, "tag_list.json"), "w", encoding="utf-8") as f:
        json.dump({"prompt": PROMPT, "tags": TAGS}, f, indent=2)
    return out


def main():
    os.makedirs(OUT, exist_ok=False)
    shutil.copy(__file__, os.path.join(OUT, "run_e3_tags_code_copy.py"))
    log = open(os.path.join(OUT, "run_log.txt"), "w", encoding="utf-8")

    def say(*a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        log.write(msg + "\n"); log.flush()

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    t0 = time.time()
    tags = compute_tags()
    say(f"tags computed: {len(tags['names'])} prompts in {time.time() - t0:.0f}s")
    d = E.load_train_val()
    vkeep = tags["val"]["has_image"].astype(bool)
    assert tags["train"]["ids"] == [r["id"] for r in E.load_split("train")]
    assert [i for i, k in zip(tags["val"]["ids"], vkeep) if k] == d["v_ids"]
    Gtr_raw = tags["train"]["sim"]
    Gva_raw = tags["val"]["sim"][vkeep]
    mu, sd = Gtr_raw.mean(0), Gtr_raw.std(0) + 1e-6          # TRAIN statistics only
    Gtr, Gva = (Gtr_raw - mu) / sd, (Gva_raw - mu) / sd
    groups = np.array(tags["groups"])
    ident_cols = np.where(groups == "identity")[0]

    # train correlation of each identity tag with the label (dataset association)
    corr = {tags["names"][j]: float(np.corrcoef(Gtr[:, j], d["ty"])[0, 1]) for j in ident_cols}
    say("train corr(identity tag, harmful):", json.dumps(dict(sorted(corr.items(), key=lambda kv: -abs(kv[1]))[:10])))

    c = dict(E.BASE)
    config = {"base": c, "tag_dim": TAG_DIM, "tag_drop": TAG_DROP, "prompt": PROMPT, "variants": VARIANTS,
              "selection_rule": "5-fold CV in train, OOF accuracy, ties by OOF AUROC", "seeds": [42, 43, 44]}
    E.dump(os.path.join(OUT, "config.json"), config)

    # ---------------- CV (train only) ----------------
    cv = {}
    for name, grp in VARIANTS.items():
        cols = np.where(np.isin(groups, grp))[0]
        G = torch.from_numpy(Gtr[:, cols]).float()
        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        oof = np.zeros(len(d["ty"])); folds = []
        for k, (a, b) in enumerate(skf.split(np.zeros(len(d["ty"])), d["ty"])):
            m, ep = train(c, 42 + k, d["tt"][a], d["ti"][a], G[a], d["ty"][a], d["tt"][b], d["ti"][b], G[b], d["ty"][b])
            p = predict(m, d["tt"][b], d["ti"][b], G[b]); oof[b] = p
            folds.append(round(choose_threshold_on_val(d["ty"][b], p)["accuracy"], 4))
        tsel = choose_threshold_on_val(d["ty"], oof)
        cv[name] = {"oof_acc": tsel["accuracy"], "oof_auroc": float(roc_auc_score(d["ty"], oof)), "folds_acc": folds,
                    "n_tags": int(len(cols))}
        say(f"[CV] {name}: OOF acc={tsel['accuracy']:.4f} AUROC={cv[name]['oof_auroc']:.4f} folds={folds}")
    say("[CV] reference original ALIGN (E1 run, same folds): OOF acc=0.8120 AUROC=0.8710")
    selected = max(cv, key=lambda k: (round(cv[k]["oof_acc"], 4), cv[k]["oof_auroc"]))
    say("[CV] selected:", selected)
    E.dump(os.path.join(OUT, "cv_results.json"), dict(cv, selected=selected))

    # ---------------- final: 3 seeds per variant ----------------
    base = np.mean(E.baseline_val_probs(), axis=0)
    t_base = choose_threshold_on_val(d["vy"], base)["threshold"]
    ds = d["v_dev_seen"]
    results = {"selected": selected, "baseline_align_ensemble": E.full_report(d["vy"], base, t_base, ds),
               "identity_baseline": E.identity_analysis(d["vy"], base, t_base, d["v_text"])}
    for name, grp in VARIANTS.items():
        cols = np.where(np.isin(groups, grp))[0]
        Gt, Gv = torch.from_numpy(Gtr[:, cols]).float(), torch.from_numpy(Gva[:, cols]).float()
        probs, models = [], []
        for s in (42, 43, 44):
            m, ep = train(c, s, d["tt"], d["ti"], Gt, d["ty"], d["vt"], d["vi"], Gv, d["vy"])
            p = predict(m, d["vt"], d["vi"], Gv); probs.append(p); models.append(m)
            rep = report_validation(f"E3_tags_{name}_seed{s}", d["vy"], p, dict(config["base"], variant=name, seed=s,
                                                                                best_epoch=ep, n_tags=len(cols)))
            torch.save({"model_state_dict": m.state_dict(), "variant": name, "tag_columns": cols.tolist(),
                        "tag_mean": mu, "tag_std": sd, "val_prob": p, "best_epoch": ep,
                        "val_threshold_record": rep["val_selected"]}, os.path.join(OUT, f"e3_{name}_seed{s}.pt"))
            say(f"[{name}] seed {s}: best_epoch={ep} acc={rep['val_selected']['accuracy']:.4f} "
                f"(t={rep['val_selected']['threshold']:.2f}) AUROC={rep['val_selected']['auroc']:.4f}")
        ens = np.mean(probs, 0)
        er = report_validation(f"E3_tags_{name}_ENSEMBLE3", d["vy"], ens, dict(variant=name, ensemble="mean of 3 seeds"))
        t_new = er["val_selected"]["threshold"]
        m_ds = compute_metrics(d["vy"][ds], ens[ds], t_new); m_ds["selected_on"] = "val"
        _append_log(f"E3_tags_{name}_ENSEMBLE3", "val_dev_seen_subset", {"threshold_from": "val614"}, m_ds,
                    compute_metrics(d["vy"][ds], ens[ds], 0.5), bootstrap_ci(d["vy"][ds], ens[ds], t_new))
        r = {"seeds": [{"seed": s, "acc": choose_threshold_on_val(d["vy"], p)["accuracy"], "auroc": float(roc_auc_score(d["vy"], p))}
                       for s, p in zip((42, 43, 44), probs)],
             "ensemble": E.full_report(d["vy"], ens, t_new, ds),
             "identity_words": E.identity_analysis(d["vy"], ens, t_new, d["v_text"]),
             "vs_baseline_val614": E.compare(d["vy"], ens, t_new, base, t_base),
             "vs_baseline_dev_seen500": E.compare(d["vy"][ds], ens[ds], t_new, base[ds], t_base)}
        if name == "A_all_tags":
            # memes whose image strongly matches an identity tag (above the train 90th percentile on any)
            thr90 = np.percentile(Gtr[:, ident_cols], 90, axis=0)
            strong = (Gva[:, ident_cols] > thr90).any(1)
            pred_new, pred_base = ens >= t_new, base >= t_base
            safe = d["vy"] == 0
            r["identity_image_tags"] = {
                "n_val_strong_identity_image": int(strong.sum()),
                "fp_rate_strong_identity": {"e3": float(pred_new[strong & safe].mean()), "align": float(pred_base[strong & safe].mean())},
                "fp_rate_other": {"e3": float(pred_new[~strong & safe].mean()), "align": float(pred_base[~strong & safe].mean())},
                "fn_rate_strong_identity": {"e3": float(1 - pred_new[strong & ~safe].mean()), "align": float(1 - pred_base[strong & ~safe].mean())},
            }
            # ablation: neutralise identity tags (train mean = 0 after standardisation)
            pos = [list(cols).index(j) for j in ident_cols]
            Gv0 = Gv.clone(); Gv0[:, pos] = 0.0
            p0 = np.mean([predict(m, d["vt"], d["vi"], Gv0) for m in models], 0)
            r["identity_tag_ablation"] = {
                "mean_abs_prob_change": float(np.abs(p0 - ens).mean()),
                "predictions_flipped": int(((p0 >= t_new) != (ens >= t_new)).sum()),
                "acc_without_identity_tags": float(((p0 >= t_new) == d["vy"]).mean()),
                "fp_rate_safe_with_vs_without": [float((ens[safe] >= t_new).mean()), float((p0[safe] >= t_new).mean())],
            }
        results[name] = r
        say(f"[{name}] ENSEMBLE val614 acc={r['ensemble']['val614']['accuracy']:.4f} AUROC={r['ensemble']['val614']['auroc']:.4f} "
            f"| dev_seen500 acc={r['ensemble']['dev_seen500']['accuracy']:.4f} | vs ALIGN: {json.dumps(r['vs_baseline_val614'])}")
    results["train_identity_tag_label_corr"] = corr
    E.dump(os.path.join(OUT, "results.json"), results)
    say(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
