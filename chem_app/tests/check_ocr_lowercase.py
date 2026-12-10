"""
Does lowercasing OCR text hurt the text model? Validation split only, no tuning, writes nothing.

Compares the existing model on val texts as stored vs the same texts lowercased:
  ThreatCore val: 3-class threat accuracy (argmax)      MHS val: hate head F1 at the trainer's threshold
  .venv\\Scripts\\python.exe -m chem_app.tests.check_ocr_lowercase [--n 600]
"""
import argparse

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from chem_app.inference.text_model_inference import UnifiedTextModel
from chem_text.train_unified_text_v2 import load_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    a = ap.parse_args()
    torch.set_num_threads(4)
    df = load_table()
    df = df[df.split == "val"]
    rng = np.random.default_rng(1)
    m = UnifiedTextModel()
    m.load()
    thr = m.status()["thresholds"]["hate"]
    tc = df[df.ds == "tc"]
    tc = tc.iloc[rng.choice(len(tc), min(a.n, len(tc)), replace=False)]
    mh = df[df.ds == "mh"]
    mh = mh.iloc[rng.choice(len(mh), min(a.n, len(mh)), replace=False)]
    y_mh = (mh.soft_hate.to_numpy() > 0.5).astype(int)
    for tag, f in (("as stored", lambda s: s), ("lowercased", str.lower)):
        p3, _, _ = m.predict_raw([f(t) for t in tc.text], normalise_text=False)
        _, pb, _ = m.predict_raw([f(t) for t in mh.text], normalise_text=False)
        print(f"{tag:11s} ThreatCore val n={len(tc)} threat acc={accuracy_score(tc.threat3, p3.argmax(1)):.3f} | "
              f"MHS val n={len(mh)} hate F1@{thr}={f1_score(y_mh, pb[:, 0] >= thr):.3f}")


if __name__ == "__main__":
    main()
