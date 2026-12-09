"""Train ONE unified multi-task text model on ThreatCore + Measuring Hate Speech (v2).

v2 = v1 (train_unified_text_v1.py, kept unchanged) + target-group heads.

Reads (never modifies):
  data/threatcore_v1/working/threatcore_clean_v1.csv
  data/measuring_hate_speech_v1/working/mhs_comments_clean_v1.csv
  E:/policy-guard-data/chem_text_unified_v1/features/<enc>/all.pt
Writes (new files only, refuses to overwrite):
  E:/policy-guard-data/chem_text_unified_v1/checkpoints_v2/<variant>_seed<s>.pt
  E:/policy-guard-data/chem_text_unified_v1/predictions_v2/<variant>_val.pt
Prints all metrics to the console (no report files).

Data use (same splits as v1):
  * split == "test" rows of both datasets are never loaded.
  * split == "train" -> fit (90%) / inner-dev (10%, fixed seed 42): early stopping + thresholds.
  * split == "val" -> reporting only.
  * Hateful Memes / CHEM test_seen and test_unseen are not touched.

Heads (shared MLP trunk over frozen features; a label a dataset lacks is masked, never guessed):
  threat3   : softmax non / implicit / explicit                    (ThreatCore rows)
  mhs_bin   : sigmoid hate / insult / humiliate / violence / dehumanize (MHS rows; soft targets)
  mhs_score : regression on standardised hate_speech_score          (MHS rows)
  target    : sigmoid race / religion / origin / gender / sexuality / age / disability / politics
              (MHS rows; majority of raters said the comment targets that group)
"Gender-based hate" is NOT a trained label: it is reported as a derived signal
P(hate) x P(target gender) and checked against (label_hate AND target_gender).
"""
import os, sys, argparse
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, roc_auc_score,
                             confusion_matrix, f1_score)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TC = os.path.join(ROOT, "data", "threatcore_v1", "working", "threatcore_clean_v1.csv")
MH = os.path.join(ROOT, "data", "measuring_hate_speech_v1", "working", "mhs_comments_clean_v1.csv")
BASE = r"E:\policy-guard-data\chem_text_unified_v1"
THREAT_NAMES = ["non threat", "implicit threat", "explicit threat"]
BIN = ["hate", "insult", "humiliate", "violence", "dehumanize"]
TGT = ["race", "religion", "origin", "gender", "sexuality", "age", "disability", "politics"]
QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2026": "..."})


def load_table():
    tc = pd.read_csv(TC); mh = pd.read_csv(MH)
    a = pd.DataFrame({"uid": "tc_" + tc.orig_row.astype(str), "ds": "tc", "split": tc.split,
                      "text": tc.text_clean, "threat3": tc.label3, "origin": tc.origin})
    b = pd.DataFrame({"uid": "mh_" + mh.comment_id.astype(str), "ds": "mh", "split": mh.split,
                      "text": mh.text_clean, "threat3": -1, "origin": "MHS",
                      "score": mh.hate_speech_score, "soft_hate": mh.label_hate.astype(float),
                      **{f"soft_{c}": mh[f"{c}_agree_frac"] for c in BIN[1:]},
                      **{f"tgt_{t}": mh[f"target_{t}"].astype(float) for t in TGT}})
    df = pd.concat([a, b], ignore_index=True)
    df["text"] = df.text.astype(str).map(lambda s: s.translate(QUOTES))
    df = df[df.split != "test"].reset_index(drop=True)
    # inner dev: identical procedure and seed to v1 (same rows)
    rng = np.random.default_rng(42)
    df["part"] = df.split
    tr = df.index[df.split == "train"].to_numpy()
    strat = df.loc[tr, "ds"] + "_" + df.loc[tr, "threat3"].astype(str) + "_" + df.loc[tr, "soft_hate"].fillna(-1).astype(str)
    for _, idx in pd.Series(tr, index=tr).groupby(strat.values):
        idx = idx.to_numpy().copy(); rng.shuffle(idx)
        df.loc[idx[: round(len(idx) * 0.10)], "part"] = "dev"
    df.loc[df.part == "train", "part"] = "fit"
    return df


def targets(df):
    y3 = torch.tensor(df.threat3.to_numpy(), dtype=torch.long)
    yb = torch.tensor(df[[f"soft_{c}" for c in BIN]].fillna(-1).to_numpy(), dtype=torch.float32)
    ys = torch.tensor(df.score.fillna(0).to_numpy(), dtype=torch.float32)
    yt = torch.tensor(df[[f"tgt_{t}" for t in TGT]].fillna(-1).to_numpy(), dtype=torch.float32)
    ms = torch.tensor((df.ds == "mh").to_numpy())
    return y3, yb, ys, yt, ms


def load_feats(df, encs, feat_root=None):
    blocks = []
    for e in encs:
        d = torch.load(os.path.join(feat_root or os.path.join(BASE, "features"), e, "all.pt"))
        pos = {u: i for i, u in enumerate(d["uid"])}
        idx = torch.tensor([pos[u] for u in df.uid])
        blocks.append(d["feats"][idx].float())
        if "logits" in d:
            blocks.append(d["logits"][idx].float())
    return torch.cat(blocks, 1)


class Unified(nn.Module):
    def __init__(self, d, h=512, p=0.3):
        super().__init__()
        self.trunk = nn.Sequential(nn.Dropout(0.1), nn.Linear(d, h), nn.GELU(), nn.Dropout(p),
                                   nn.Linear(h, 256), nn.GELU(), nn.Dropout(p))
        self.threat = nn.Linear(256, 3)
        self.mhs_bin = nn.Linear(256, len(BIN))
        self.mhs_score = nn.Linear(256, 1)
        self.target = nn.Linear(256, len(TGT))

    def forward(self, x):
        z = self.trunk(x)
        return self.threat(z), self.mhs_bin(z), self.mhs_score(z).squeeze(-1), self.target(z)


def loss_fn(out, y3, yb, ys, yt, ms, cw):
    l3, lb, lsc, lt = out
    loss = 0.0
    m3 = y3 >= 0
    if m3.any():
        loss = loss + F.cross_entropy(l3[m3], y3[m3], weight=cw)
    if ms.any():
        loss = loss + F.binary_cross_entropy_with_logits(lb[ms], yb[ms]) * 2.0
        loss = loss + 0.5 * F.mse_loss(lsc[ms], ys[ms])
        loss = loss + F.binary_cross_entropy_with_logits(lt[ms], yt[ms])
    return loss


def predict(model, X):
    model.eval()
    with torch.no_grad():
        l3, lb, ls, lt = model(X)
    return F.softmax(l3, -1), torch.sigmoid(lb), ls, torch.sigmoid(lt)


def train_one(X, df, seed, epochs=60, patience=8):
    torch.manual_seed(seed); np.random.seed(seed)
    fit, dev = (df.part == "fit").to_numpy(), (df.part == "dev").to_numpy()
    mu, sd = X[fit].mean(0), X[fit].std(0) + 1e-6
    Xn = (X - mu) / sd
    fm = fit & (df.ds == "mh").to_numpy()
    sc_mu = float(df.score[fm].mean()); sc_sd = float(df.score[fm].std())
    d2 = df.copy(); d2["score"] = (d2.score - sc_mu) / sc_sd
    y3, yb, ys, yt, ms = targets(d2)
    cnt = torch.bincount(y3[torch.tensor(fit) & (y3 >= 0)], minlength=3).float()
    cw = (cnt.sum() / cnt).sqrt(); cw = cw / cw.mean()
    model = Unified(X.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    fi = torch.tensor(np.where(fit)[0]); di = torch.tensor(np.where(dev)[0])
    best, best_state, bad, best_ep = 1e9, None, 0, -1
    for ep in range(epochs):
        model.train()
        perm = fi[torch.randperm(len(fi))]
        for s in range(0, len(perm), 256):
            b = perm[s:s + 256]
            loss = loss_fn(model(Xn[b]), y3[b], yb[b], ys[b], yt[b], ms[b], cw)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(loss_fn(model(Xn[di]), y3[di], yb[di], ys[di], yt[di], ms[di], cw))
        if vl < best - 1e-4:
            best, bad, best_ep = vl, 0, ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, {"mu": mu, "sd": sd, "score_mu": sc_mu, "score_sd": sc_sd, "best_epoch": best_ep,
                   "dev_loss": best, "class_weights": cw}


def truth_bin(df):
    t = {"hate": df.soft_hate.to_numpy()}
    for c in BIN[1:]:
        t[c] = (df[f"soft_{c}"].to_numpy() >= 0.5).astype(float)
    return t


def truth_tgt(df):
    return {t: df[f"tgt_{t}"].to_numpy() for t in TGT}


def best_thr(y, p):
    best = (0.5, -1)
    for t in np.arange(0.05, 0.96, 0.01):
        f = f1_score(y, p >= t, zero_division=0)
        if f > best[1]:
            best = (round(float(t), 2), f)
    return best[0]


def pick_thresholds(pb, pt, df_dev):
    tb, tt = truth_bin(df_dev), truth_tgt(df_dev)
    th = {c: best_thr(tb[c], pb[:, j]) for j, c in enumerate(BIN)}
    th.update({f"tgt_{t}": best_thr(tt[t], pt[:, j]) for j, t in enumerate(TGT)})
    th["gender_hate"] = best_thr(tb["hate"] * tt["gender"], pb[:, 0] * pt[:, TGT.index("gender")])
    return th


def threat_metrics(p3, y):
    pred = p3.argmax(1)
    P, R, Fm, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    try:
        au = roc_auc_score(y, p3, multi_class="ovr", average="macro", labels=[0, 1, 2])
    except ValueError:
        au = float("nan")
    yb = (y > 0).astype(int); pb = 1 - p3[:, 0]
    bp, br, bf, _ = precision_recall_fscore_support(yb, pb >= 0.5, average="binary", zero_division=0)
    return {"acc": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"), "auroc": au,
            "P": P, "R": R, "F1": Fm, "support": [(y == k).sum() for k in range(3)],
            "bin_acc": accuracy_score(yb, pb >= 0.5), "bin_P": bp, "bin_R": br, "bin_F1": bf,
            "bin_auroc": roc_auc_score(yb, pb) if len(set(yb)) > 1 else float("nan"),
            "cm": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist()}


def report_threat(p3, y, tag):
    m = threat_metrics(p3, y)
    print(f"  [{tag}] n={len(y)}  3-class acc {m['acc']:.3f}  macro-F1 {m['macro_f1']:.3f}  macro-AUROC(ovr) {m['auroc']:.3f}")
    for k, n in enumerate(THREAT_NAMES):
        print(f"      {n:16s} P {m['P'][k]:.3f}  R {m['R'][k]:.3f}  F1 {m['F1'][k]:.3f}  (support {m['support'][k]})")
    print(f"      any-threat vs non @0.5: acc {m['bin_acc']:.3f} P {m['bin_P']:.3f} R {m['bin_R']:.3f} F1 {m['bin_F1']:.3f} AUROC {m['bin_auroc']:.3f}")
    print("      confusion (rows=true non/impl/expl, cols=pred):", m["cm"])
    return m


def bin_line(name, y, p, t):
    pr = p >= t
    P, R, Fm, _ = precision_recall_fscore_support(y, pr, average="binary", zero_division=0)
    au = roc_auc_score(y, p) if len(set(y)) > 1 else float("nan")
    cm = confusion_matrix(y, pr, labels=[0, 1]).tolist()
    print(f"  {name:13s} pos {int(y.sum()):5d}/{len(y)}  AUROC {au:.3f}  @thr {t:.2f}: acc {accuracy_score(y, pr):.3f} "
          f"P {P:.3f} R {R:.3f} F1 {Fm:.3f}  [[TN,FP],[FN,TP]]={cm}")
    return {"auroc": au, "acc": accuracy_score(y, pr), "P": P, "R": R, "F1": Fm}


def report_mhs(pb, ps, pt, df_v, th, sc_mu, sc_sd):
    tb, tt = truth_bin(df_v), truth_tgt(df_v)
    out = {}
    print("  -- harm categories (MHS) --")
    for j, c in enumerate(BIN):
        out[c] = bin_line(c, tb[c], pb[:, j], th[c])
    s = ps * sc_sd + sc_mu; ty = df_v.score.to_numpy()
    print(f"  hate_speech_score: Pearson r {np.corrcoef(s, ty)[0, 1]:.3f}  MAE {np.abs(s - ty).mean():.3f}")
    print("  -- target groups (MHS) --")
    for j, t in enumerate(TGT):
        out[f"tgt_{t}"] = bin_line(t, tt[t], pt[:, j], th[f"tgt_{t}"])
    print("  -- derived (not a trained label): gender-targeted hate = P(hate) x P(target gender) --")
    out["gender_hate"] = bin_line("gender_hate", tb["hate"] * tt["gender"], pb[:, 0] * pt[:, TGT.index("gender")], th["gender_hate"])
    return out


def load_model(path):
    ck = torch.load(path)
    m = Unified(ck["in_dim"]); m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck["meta"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", default="toxic_bert", help="comma list: toxic_bert,roberta_base")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--probe_origin", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    df = load_table()
    print("rows by part/dataset:", df.groupby(["part", "ds"]).size().to_dict())
    encs = a.encoders.split(","); variant = "unified_mlp_v2_" + "+".join(encs)
    X = load_feats(df, encs)
    print(f"variant {variant}: features {tuple(X.shape)}")
    tcm = (df.ds == "tc").to_numpy(); mhm = (df.ds == "mh").to_numpy()
    fit = (df.part == "fit").to_numpy(); val = (df.split == "val").to_numpy(); dev = (df.part == "dev").to_numpy()
    if a.probe_origin:
        from sklearn.linear_model import LogisticRegression
        y = (df.origin == "Generated").to_numpy().astype(int)
        Xs = ((X - X[fit].mean(0)) / (X[fit].std(0) + 1e-6)).numpy()
        clf = LogisticRegression(max_iter=3000, C=0.5).fit(Xs[fit & tcm], y[fit & tcm])
        print(f"origin probe (Generated vs Dataset) on ThreatCore val: AUROC {roc_auc_score(y[val & tcm], clf.predict_proba(Xs[val & tcm])[:, 1]):.3f}")
        return
    ck_dir = os.path.join(BASE, "checkpoints_v2"); pr_dir = os.path.join(BASE, "predictions_v2")
    os.makedirs(ck_dir, exist_ok=True); os.makedirs(pr_dir, exist_ok=True)
    vt = df[val & tcm]; vm = df[val & mhm]; dm = df[dev & mhm]
    P3, PB, PS, PT, PBd, PTd, metas = [], [], [], [], [], [], []
    for s in [int(x) for x in a.seeds.split(",")]:
        path = os.path.join(ck_dir, f"{variant}_seed{s}.pt")
        if os.path.exists(path):
            sys.exit(f"Refusing to overwrite {path}")
        model, meta = train_one(X, df, s)
        p3, pb, ps, pt = predict(model, (X - meta["mu"]) / meta["sd"])
        th = pick_thresholds(pb[dev & mhm].numpy(), pt[dev & mhm].numpy(), dm)
        meta.update({"thresholds": th, "encoders": encs, "seed": s, "threat_names": THREAT_NAMES, "bin_heads": BIN,
                     "target_heads": TGT, "variant": variant,
                     "text_normalisation": "whitespace collapsed, curly quotes -> straight, max 128 tokens"})
        torch.save({"state_dict": model.state_dict(), "meta": meta, "in_dim": X.shape[1]}, path)
        print(f"\n=== {variant} seed {s}: best epoch {meta['best_epoch']}, inner-dev loss {meta['dev_loss']:.4f}; saved {path}")
        report_threat(p3[val & tcm].numpy(), vt.threat3.to_numpy(), f"seed {s} ThreatCore val, all")
        sb = truth_bin(vm)
        print("      seed", s, "MHS val AUROC:", {c: round(roc_auc_score(sb[c], pb[val & mhm].numpy()[:, j]), 3) for j, c in enumerate(BIN)})
        P3.append(p3[val & tcm].numpy()); PB.append(pb[val & mhm].numpy()); PS.append(ps[val & mhm].numpy())
        PT.append(pt[val & mhm].numpy()); PBd.append(pb[dev & mhm].numpy()); PTd.append(pt[dev & mhm].numpy()); metas.append(meta)
    p3, pb, ps, pt = (np.mean(x, 0) for x in (P3, PB, PS, PT))
    th = pick_thresholds(np.mean(PBd, 0), np.mean(PTd, 0), dm)
    print(f"\n=== {variant}: ENSEMBLE of {len(P3)} seeds, VALIDATION (thresholds from inner-dev: {th}) ===")
    report_threat(p3, vt.threat3.to_numpy(), "ThreatCore val, all")
    for o in ("Dataset", "Generated"):
        m = (vt.origin == o).to_numpy(); report_threat(p3[m], vt.threat3.to_numpy()[m], f"ThreatCore val, {o} (real text)" if o == "Dataset" else f"ThreatCore val, {o}")
    report_mhs(pb, ps, pt, vm, th, metas[0]["score_mu"], metas[0]["score_sd"])
    pp = os.path.join(pr_dir, f"{variant}_val.pt")
    if not os.path.exists(pp):
        torch.save({"uid_tc": vt.uid.tolist(), "p3": p3, "uid_mh": vm.uid.tolist(), "pb": pb, "ps": ps, "pt": pt,
                    "ensemble_thresholds": th}, pp)
        print("saved", pp)


if __name__ == "__main__":
    main()
