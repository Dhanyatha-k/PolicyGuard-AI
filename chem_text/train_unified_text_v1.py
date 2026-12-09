"""Train ONE unified multi-task text model on ThreatCore + Measuring Hate Speech (v1).

Reads (never modifies):
  data/threatcore_v1/working/threatcore_clean_v1.csv
  data/measuring_hate_speech_v1/working/mhs_comments_clean_v1.csv
  E:/policy-guard-data/chem_text_unified_v1/features/<enc>/all.pt
Writes (new files only, refuses to overwrite):
  E:/policy-guard-data/chem_text_unified_v1/checkpoints/<variant>_seed<s>.pt
  E:/policy-guard-data/chem_text_unified_v1/predictions/<variant>_val.pt
Prints all metrics to the console (no report files).

Data use:
  * split == "test" rows of both datasets are never loaded into training or evaluation here.
  * split == "train" is divided into fit (90%) and inner-dev (10%); inner-dev is used
    for early stopping and for choosing binary thresholds.
  * split == "val" is only used to report metrics and compare variants.
  * Hateful Memes / CHEM test_seen and test_unseen are not touched.

Model: shared trunk (MLP) over frozen sentence features, with masked task heads:
  threat3  : softmax over non/implicit/explicit   (ThreatCore rows only)
  mhs_bin  : 5 sigmoid heads hate/insult/humiliate/violence/dehumanize (MHS rows only)
             trained on soft targets (fraction of raters who agree), hate on IRT score > 0.5
  mhs_score: regression on the standardised hate_speech_score (MHS rows only)
A label that a dataset does not have is masked out of the loss, never guessed.
"""
import os, sys, argparse, json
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
QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2026": "..."})


def load_table():
    tc = pd.read_csv(TC); mh = pd.read_csv(MH)
    a = pd.DataFrame({"uid": "tc_" + tc.orig_row.astype(str), "ds": "tc", "split": tc.split,
                      "text": tc.text_clean, "threat3": tc.label3, "origin": tc.origin})
    b = pd.DataFrame({"uid": "mh_" + mh.comment_id.astype(str), "ds": "mh", "split": mh.split,
                      "text": mh.text_clean, "threat3": -1, "origin": "MHS",
                      "score": mh.hate_speech_score, "soft_hate": mh.label_hate.astype(float),
                      **{f"soft_{c}": mh[f"{c}_agree_frac"] for c in BIN[1:]}})
    df = pd.concat([a, b], ignore_index=True)
    df["text"] = df.text.astype(str).map(lambda s: s.translate(QUOTES))
    df = df[df.split != "test"].reset_index(drop=True)          # held-out test never loaded
    # inner dev from train, stratified by dataset + label band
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
    n = len(df)
    y3 = torch.tensor(df.threat3.to_numpy(), dtype=torch.long)
    yb = torch.tensor(df[[f"soft_{c}" for c in BIN]].fillna(-1).to_numpy(), dtype=torch.float32)
    ys = torch.tensor(df.score.fillna(0).to_numpy(), dtype=torch.float32)
    ms = torch.tensor((df.ds == "mh").to_numpy())
    return y3, yb, ys, ms


def load_feats(df, encs):
    blocks = []
    for e in encs:
        d = torch.load(os.path.join(BASE, "features", e, "all.pt"))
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

    def forward(self, x):
        z = self.trunk(x)
        return self.threat(z), self.mhs_bin(z), self.mhs_score(z).squeeze(-1)


def loss_fn(out, y3, yb, ys, ms, cw):
    l3, lb, lsc = out
    loss = 0.0
    m3 = y3 >= 0
    if m3.any():
        loss = loss + F.cross_entropy(l3[m3], y3[m3], weight=cw)
    if ms.any():
        loss = loss + F.binary_cross_entropy_with_logits(lb[ms], yb[ms]) * 2.0
        loss = loss + 0.5 * F.mse_loss(lsc[ms], ys[ms])
    return loss


def predict(model, X):
    model.eval()
    with torch.no_grad():
        l3, lb, ls = model(X)
    return F.softmax(l3, -1), torch.sigmoid(lb), ls


def train_one(X, df, seed, epochs=60, patience=8):
    torch.manual_seed(seed); np.random.seed(seed)
    fit, dev = (df.part == "fit").to_numpy(), (df.part == "dev").to_numpy()
    mu, sd = X[fit].mean(0), X[fit].std(0) + 1e-6
    Xn = (X - mu) / sd
    sc_mu = float(df.score[fit & (df.ds == "mh").to_numpy()].mean()); sc_sd = float(df.score[fit & (df.ds == "mh").to_numpy()].std())
    d2 = df.copy(); d2["score"] = (d2.score - sc_mu) / sc_sd
    y3, yb, ys, ms = targets(d2)
    cnt = torch.bincount(y3[torch.tensor(fit) & (y3 >= 0)], minlength=3).float()
    cw = (cnt.sum() / cnt).sqrt(); cw = cw / cw.mean()
    model = Unified(X.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    fi = torch.tensor(np.where(fit)[0]); di = torch.tensor(np.where(dev)[0])
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        model.train()
        perm = fi[torch.randperm(len(fi))]
        for s in range(0, len(perm), 256):
            b = perm[s:s + 256]
            loss = loss_fn(model(Xn[b]), y3[b], yb[b], ys[b], ms[b], cw)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(loss_fn(model(Xn[di]), y3[di], yb[di], ys[di], ms[di], cw))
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


def bin_truth(df):
    t = {"hate": df.soft_hate.to_numpy()}
    for c in BIN[1:]:
        t[c] = (df[f"soft_{c}"].to_numpy() >= 0.5).astype(float)
    return t


def pick_thresholds(pb, df_dev):
    truth = bin_truth(df_dev); th = {}
    for j, c in enumerate(BIN):
        p = pb[:, j]; best = (0.5, -1)
        for t in np.arange(0.05, 0.96, 0.01):
            f = f1_score(truth[c], p >= t, zero_division=0)
            if f > best[1]:
                best = (round(float(t), 2), f)
        th[c] = best[0]
    return th


def report_threat(p3, y, tag):
    pred = p3.argmax(1)
    acc = accuracy_score(y, pred)
    P, R, Fm, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    mf = f1_score(y, pred, average="macro")
    try:
        au = roc_auc_score(y, p3, multi_class="ovr", average="macro", labels=[0, 1, 2])
    except ValueError:
        au = float("nan")
    yb = (y > 0).astype(int); pb = 1 - p3[:, 0]
    bacc = accuracy_score(yb, pb >= 0.5)
    bp, br, bf, _ = precision_recall_fscore_support(yb, pb >= 0.5, average="binary", zero_division=0)
    bau = roc_auc_score(yb, pb) if len(set(yb)) > 1 else float("nan")
    print(f"  [{tag}] n={len(y)}  3-class acc {acc:.3f}  macro-F1 {mf:.3f}  macro-AUROC(ovr) {au:.3f}")
    for k, n in enumerate(THREAT_NAMES):
        print(f"      {n:16s} P {P[k]:.3f}  R {R[k]:.3f}  F1 {Fm[k]:.3f}  (support {(y == k).sum()})")
    print(f"      any-threat vs non @0.5: acc {bacc:.3f} P {bp:.3f} R {br:.3f} F1 {bf:.3f} AUROC {bau:.3f}")
    print("      confusion (rows=true non/impl/expl, cols=pred):", confusion_matrix(y, pred, labels=[0, 1, 2]).tolist())


def report_mhs(pb, ps, df_v, th, sc_mu, sc_sd):
    truth = bin_truth(df_v)
    for j, c in enumerate(BIN):
        y = truth[c]; p = pb[:, j]
        for t, nm in ((th[c], "dev-thr"), (0.5, "0.5")):
            pr = p >= t
            P, R, Fm, _ = precision_recall_fscore_support(y, pr, average="binary", zero_division=0)
            if nm == "dev-thr":
                print(f"  {c:11s} pos {int(y.sum()):5d}/{len(y)}  AUROC {roc_auc_score(y, p):.3f}  "
                      f"@{nm} {t:.2f}: acc {accuracy_score(y, pr):.3f} P {P:.3f} R {R:.3f} F1 {Fm:.3f}", end="")
            else:
                print(f"  | @0.5: acc {accuracy_score(y, pr):.3f} F1 {Fm:.3f}")
        cm = confusion_matrix(y, p >= th[c], labels=[0, 1]).tolist()
        print(f"      confusion @dev-thr [[TN,FP],[FN,TP]] = {cm}")
    s = ps * sc_sd + sc_mu; ty = df_v.score.to_numpy()
    print(f"  hate_speech_score: Pearson r {np.corrcoef(s, ty)[0, 1]:.3f}  MAE {np.abs(s - ty).mean():.3f}")


def tfidf_baseline(df):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    fit = df.part == "fit"; dev = df.part == "dev"; val = df.split == "val"
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200000, sublinear_tf=True)
    Xf = vec.fit_transform(df.text[fit]); Xd = vec.transform(df.text[dev]); Xv = vec.transform(df.text[val])
    t = df.ds == "tc"
    lr = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced")
    lr.fit(Xf[(t[fit]).to_numpy()], df.threat3[fit & t])
    vt = df[val & t]
    p3 = lr.predict_proba(Xv[(t[val]).to_numpy()])
    print("\n=== Baseline: TF-IDF + logistic regression (one linear model per task) ===")
    report_threat(p3, vt.threat3.to_numpy(), "ThreatCore val, all")
    for o in ("Dataset", "Generated"):
        m = (vt.origin == o).to_numpy(); report_threat(p3[m], vt.threat3.to_numpy()[m], f"ThreatCore val, {o}")
    m = df.ds == "mh"
    tf = bin_truth(df[fit & m]); td = df[dev & m]; tv = df[val & m]
    pbd, pbv = [], []
    for c in BIN:
        clf = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced").fit(Xf[(m[fit]).to_numpy()], tf[c])
        pbd.append(clf.predict_proba(Xd[(m[dev]).to_numpy()])[:, 1]); pbv.append(clf.predict_proba(Xv[(m[val]).to_numpy()])[:, 1])
    pbd, pbv = np.stack(pbd, 1), np.stack(pbv, 1)
    th = pick_thresholds(pbd, td)
    from sklearn.linear_model import Ridge
    rg = Ridge(alpha=3.0).fit(Xf[(m[fit]).to_numpy()], df.score[fit & m])
    ps = rg.predict(Xv[(m[val]).to_numpy()])
    print("  MHS val:")
    report_mhs(pbv, ps, tv, th, 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", default="toxic_bert", help="comma list: toxic_bert,roberta_base")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--probe_origin", action="store_true")
    a = ap.parse_args()
    df = load_table()
    print("rows by part/dataset:", df.groupby(["part", "ds"]).size().to_dict())
    if a.baseline:
        tfidf_baseline(df); return
    encs = a.encoders.split(","); variant = "unified_mlp_" + "+".join(encs)
    X = load_feats(df, encs)
    print(f"variant {variant}: features {tuple(X.shape)}")
    if a.probe_origin:
        from sklearn.linear_model import LogisticRegression
        t = (df.ds == "tc").to_numpy(); fit = (df.part == "fit").to_numpy(); val = (df.split == "val").to_numpy()
        y = (df.origin == "Generated").to_numpy().astype(int)
        Xs = ((X - X[fit].mean(0)) / (X[fit].std(0) + 1e-6)).numpy()
        clf = LogisticRegression(max_iter=3000, C=0.5).fit(Xs[fit & t], y[fit & t])
        print(f"origin probe (Generated vs Dataset) on ThreatCore val: AUROC {roc_auc_score(y[val & t], clf.predict_proba(Xs[val & t])[:, 1]):.3f}")
        return
    ck_dir = os.path.join(BASE, "checkpoints"); pr_dir = os.path.join(BASE, "predictions")
    os.makedirs(ck_dir, exist_ok=True); os.makedirs(pr_dir, exist_ok=True)
    val = (df.split == "val").to_numpy(); dev = (df.part == "dev").to_numpy()
    vt = df[val & (df.ds == "tc").to_numpy()]; vm = df[val & (df.ds == "mh").to_numpy()]
    dm = df[dev & (df.ds == "mh").to_numpy()]
    all_p3, all_pb, all_ps, all_pbd, metas = [], [], [], [], []
    for s in [int(x) for x in a.seeds.split(",")]:
        path = os.path.join(ck_dir, f"{variant}_seed{s}.pt")
        if os.path.exists(path):
            sys.exit(f"Refusing to overwrite {path}")
        model, meta = train_one(X, df, s)
        Xn = (X - meta["mu"]) / meta["sd"]
        p3, pb, ps = predict(model, Xn)
        p3v = p3[val & (df.ds == "tc").to_numpy()].numpy(); pbv = pb[val & (df.ds == "mh").to_numpy()].numpy()
        psv = ps[val & (df.ds == "mh").to_numpy()].numpy(); pbd = pb[dev & (df.ds == "mh").to_numpy()].numpy()
        th = pick_thresholds(pbd, dm)
        meta.update({"thresholds": th, "encoders": encs, "seed": s, "threat_names": THREAT_NAMES, "bin_heads": BIN,
                     "text_normalisation": "whitespace collapsed, curly quotes -> straight, max 128 tokens"})
        torch.save({"state_dict": model.state_dict(), "meta": meta, "in_dim": X.shape[1]}, path)
        print(f"\n=== {variant} seed {s}: best epoch {meta['best_epoch']}, inner-dev loss {meta['dev_loss']:.4f}; saved {path}")
        report_threat(p3v, vt.threat3.to_numpy(), "ThreatCore val, all")
        all_p3.append(p3v); all_pb.append(pbv); all_ps.append(psv); all_pbd.append(pbd); metas.append(meta)
    if len(all_p3) > 1:
        p3 = np.mean(all_p3, 0); pb = np.mean(all_pb, 0); ps = np.mean(all_ps, 0); pbd = np.mean(all_pbd, 0)
        print(f"\n=== {variant}: ENSEMBLE of {len(all_p3)} seeds (val) ===")
    else:
        p3, pb, ps, pbd = all_p3[0], all_pb[0], all_ps[0], all_pbd[0]
    report_threat(p3, vt.threat3.to_numpy(), "ThreatCore val, all")
    for o in ("Dataset", "Generated"):
        m = (vt.origin == o).to_numpy(); report_threat(p3[m], vt.threat3.to_numpy()[m], f"ThreatCore val, {o}")
    th = pick_thresholds(pbd, dm)
    print("  MHS val (thresholds from inner-dev):", th)
    report_mhs(pb, ps, vm, th, metas[0]["score_mu"], metas[0]["score_sd"])
    # cross-dataset sanity: threat head on MHS val
    Xv = X[val & (df.ds == "mh").to_numpy()]
    pt = np.mean([predict(Unified_load(X.shape[1], os.path.join(ck_dir, f"{variant}_seed{m_['seed']}.pt")), (Xv - m_["mu"]) / m_["sd"])[0].numpy() for m_ in metas], 0)
    vio = vm.soft_violence.to_numpy()
    for lo, hi, nm in ((0, 0.001, "violence agree 0"), (0.5, 1.01, "violence agree >= 0.5")):
        mm = (vio >= lo) & (vio < hi)
        print(f"  threat head on MHS val [{nm}], n={mm.sum()}: mean P(any threat) {1 - pt[mm, 0].mean():.3f}, share argmax=threat {(pt[mm].argmax(1) > 0).mean():.3f}")
    pp = os.path.join(pr_dir, f"{variant}_val.pt")
    if not os.path.exists(pp):
        torch.save({"uid_tc": vt.uid.tolist(), "p3": p3, "uid_mh": vm.uid.tolist(), "pb": pb, "ps": ps, "thresholds": th}, pp)


def Unified_load(d, path):
    m = Unified(d); m.load_state_dict(torch.load(path)["state_dict"]); m.eval(); return m


if __name__ == "__main__":
    main()
