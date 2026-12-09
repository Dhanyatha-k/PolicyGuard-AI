"""
CHEM - diagnose_align_p3.py   (read-only diagnostics for the P3 ALIGN model)

Reads: P3 align checkpoints (saved val probabilities), clip_l14_features_v1 train/val,
       chem_splits_v1 train/val records. NEVER reads test splits.
Writes: nothing except stdout (redirect it yourself if you want a copy).
Fits only small linear probes (logistic regression, fixed C=1.0, no tuning) on TRAIN
to compare text-only / image-only / multimodal; they are scored on VAL only.
Does not append to CHEM_results_log.md.

    .venv\\Scripts\\python.exe -m chem_eval.diagnose_align_p3
"""

from __future__ import annotations

import os
import re
from collections import Counter

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

from chem_eval.protocol import choose_threshold_on_val, compute_metrics, load_split

FEAT = r"E:\policy-guard-data\clip_l14_features_v1"
CK = os.path.join("model", "checkpoints")


def sec(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


def main():
    val_recs = load_split("val")
    val_img = [r for r in val_recs if r["has_image"]]
    y = np.array([r["label"] for r in val_img])

    # ---------------- TASK 1 ----------------
    sec("TASK 1: per-seed vs ensemble (val, 614 memes with images)")
    probs = []
    for s in (42, 43, 44):
        c = torch.load(os.path.join(CK, f"p3_hateclipper_align_seed{s}.pt"), weights_only=False)
        p = np.asarray(c["val_prob"])
        probs.append(p)
        tr = choose_threshold_on_val(y, p)
        print(f"seed {s}: own val threshold {tr['threshold']:.2f} acc={tr['accuracy']:.4f} | "
              f"acc@0.50={compute_metrics(y, p, 0.5)['accuracy']:.4f} | AUROC={roc_auc_score(y, p):.4f} | "
              f"acc@0.15={compute_metrics(y, p, 0.15)['accuracy']:.4f} | best_epoch={c['config']['best_epoch']}")
    ens = np.mean(probs, axis=0)
    tr = choose_threshold_on_val(y, ens)
    print(f"ENSEMBLE: threshold {tr['threshold']:.2f} acc={tr['accuracy']:.4f} prec={tr['precision']:.4f} "
          f"rec={tr['recall']:.4f} f1={tr['f1']:.4f} AUROC={tr['auroc']:.4f} cm={tr['confusion_matrix']}")
    print("Ensemble accuracy vs threshold (shows how flat the optimum is):")
    for t in (0.05, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60):
        m = compute_metrics(y, ens, t)
        print(f"   t={t:.2f} acc={m['accuracy']:.4f} rec={m['recall']:.4f} prec={m['precision']:.4f}")
    print("Ensemble prob quantiles: safe", np.round(np.quantile(ens[y == 0], [.1, .25, .5, .75, .9]), 3),
          "| harmful", np.round(np.quantile(ens[y == 1], [.1, .25, .5, .75, .9]), 3))
    print("Mean predicted prob", round(float(ens.mean()), 3), "| train harmful rate 0.355 | val harmful rate",
          round(float(y.mean()), 3))

    # ---------------- TASK 2 ----------------
    sec("TASK 2a: errors of the ensemble at t=0.15")
    pred = (ens >= tr["threshold"]).astype(int)
    fp = [i for i in range(len(y)) if pred[i] == 1 and y[i] == 0]
    fn = [i for i in range(len(y)) if pred[i] == 0 and y[i] == 1]
    print(f"FP={len(fp)} FN={len(fn)}")
    for name, idx, order in (("FALSE POSITIVES (most confident)", fp, -1), ("FALSE NEGATIVES (most confident)", fn, 1)):
        print(f"\n{name}:")
        for i in sorted(idx, key=lambda i: order * ens[i])[:12]:
            r = val_img[i]
            print(f"   id={r['id']} p={ens[i]:.3f} src={r['source']} text={r['text'][:110]!r}")

    # subset analyses
    src = np.array([r["source"] for r in val_img])
    for s in ("dev_seen", "dev_unseen"):
        m = src == s
        if m.any():
            mm = compute_metrics(y[m], ens[m], tr["threshold"])
            print(f"\nSubset {s}: n={m.sum()} acc={mm['accuracy']:.4f} AUROC={mm['auroc']:.4f} harmful_rate={y[m].mean():.3f}")
    words = np.array([len(r["text"].split()) for r in val_img])
    for lo, hi in ((0, 8), (8, 15), (15, 1000)):
        m = (words >= lo) & (words < hi)
        mm = compute_metrics(y[m], ens[m], tr["threshold"])
        print(f"Text length {lo}-{hi - 1} words: n={m.sum()} acc={mm['accuracy']:.4f} AUROC={mm['auroc']:.4f}")
    conf = np.abs(ens - tr["threshold"])
    for lo, hi in ((0, .05), (.05, .15), (.15, 1)):
        m = (conf >= lo) & (conf < hi)
        print(f"|p - t| in [{lo},{hi}): n={m.sum()} acc={accuracy_score(y[m], pred[m]):.4f}")

    tok = lambda t: set(re.findall(r"[a-z']+", t.lower()))
    fp_words = Counter(w for i in fp for w in tok(val_img[i]["text"]))
    fn_words = Counter(w for i in fn for w in tok(val_img[i]["text"]))
    stop = set("the a an and to of is in it you i that for on my your with are be this when they we me so not but at have just what like do all was he she his her if no".split())
    print("Most common words in FP texts:", [w for w, _ in fp_words.most_common(60) if w not in stop][:20])
    print("Most common words in FN texts:", [w for w, _ in fn_words.most_common(60) if w not in stop][:20])

    # ---------------- probes ----------------
    sec("TASK 2b: linear probes (logistic regression C=1, fit on train, scored on val)")
    tr_d = torch.load(os.path.join(FEAT, "train.pt"), weights_only=False)
    va_d = torch.load(os.path.join(FEAT, "val.pt"), weights_only=False)
    Tt, Ti, Ty = tr_d["clip_text"].numpy(), tr_d["clip_image"].numpy(), tr_d["labels"].numpy()
    keep = va_d["has_image"].numpy().astype(bool)
    Vt, Vi, Vy = va_d["clip_text"].numpy(), va_d["clip_image"].numpy(), va_d["labels"].numpy()
    feats = {
        "text only": (Tt, Vt[keep]),
        "image only": (Ti, Vi[keep]),
        "concat [t, i]": (np.hstack([Tt, Ti]), np.hstack([Vt, Vi])[keep]),
        "product t*i": (Tt * Ti, (Vt * Vi)[keep]),
        "concat + product": (np.hstack([Tt, Ti, Tt * Ti]), np.hstack([Vt, Vi, Vt * Vi])[keep]),
    }
    text_probe = None
    for name, (Xtr, Xva) in feats.items():
        clf = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, Ty)
        p = clf.predict_proba(Xva)[:, 1]
        t = choose_threshold_on_val(Vy[keep], p)
        print(f"{name:18s} val AUROC={roc_auc_score(Vy[keep], p):.4f} acc@valthr={t['accuracy']:.4f} "
              f"(t={t['threshold']:.2f}) acc@0.50={compute_metrics(Vy[keep], p, 0.5)['accuracy']:.4f}")
        if name == "text only":
            text_probe = (clf, t["threshold"])

    sec("TASK 2c: missing images")
    miss = ~keep
    print(f"val rows without image: {miss.sum()} labels={Counter(Vy[miss].tolist())}")
    clf, t = text_probe
    pm = clf.predict_proba(Vt[miss])[:, 1]
    print(f"text-only probe on those {miss.sum()} memes: predicted harmful={int((pm >= t).sum())} "
          f"(all are labelled safe) -> fallback accuracy {np.mean((pm >= t) == Vy[miss]):.3f}")
    print(f"val harmful rate with images {Vy[keep].mean():.3f} vs all 640 {Vy.mean():.3f}")
    print("Majority-class accuracy: 614-meme val", round(1 - Vy[keep].mean(), 4), "| 640-meme val", round(1 - Vy.mean(), 4))


if __name__ == "__main__":
    main()
