"""
Build the hate-severity reference for the severity-aware text score (new file, 2026-12-10, user-approved option A).

Reference = distribution of the unified text model's OWN predicted MHS hate_speech_score (its trained IRT-severity
regression head; 3-seed ensemble, de-standardised) over MHS TRAIN-split comments that the model flags with any MHS
harm head at the ensemble thresholds. Only the train split is used (load_table drops test; val is not used here).
Saved as 1001 quantiles. Refuses to overwrite.

  .venv\\Scripts\\python.exe -m chem_app.tools.build_text_severity_reference
"""
import json
import os
import sys

import numpy as np

from chem_text.train_unified_text_v2 import load_table, load_feats, load_model, predict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "text_severity_reference_v1.json")
CK = [rf"E:\policy-guard-data\chem_text_unified_v1\checkpoints_v2\unified_mlp_v2_toxic_bert+roberta_base_seed{s}.pt"
      for s in (42, 43, 44)]
TH = {"hate": 0.31, "insult": 0.35, "humiliate": 0.38, "violence": 0.25, "dehumanize": 0.3}


def main():
    if os.path.exists(OUT):
        sys.exit(f"refusing to overwrite {OUT}")
    df = load_table()
    df = df[(df.split == "train") & (df.ds == "mh")].reset_index(drop=True)
    X = load_feats(df, ["toxic_bert", "roberta_base"])
    PB, PS = [], []
    for c in CK:
        m, meta = load_model(c)
        _, pb, ps, _ = predict(m, (X - meta["mu"]) / meta["sd"])
        PB.append(pb.numpy()); PS.append(ps.numpy() * meta["score_sd"] + meta["score_mu"])
    pb, ps = np.mean(PB, 0), np.mean(PS, 0)
    flagged = (pb >= np.array(list(TH.values()))).any(1)
    ref = ps[flagged]
    q = np.quantile(ref, np.linspace(0, 1, 1001))
    json.dump({"version": "text_severity_reference_v1",
               "what": "quantiles of predicted MHS hate_speech_score (IRT severity head, 3-seed ensemble)",
               "population": "MHS train split, comments flagged by any MHS harm head at ensemble thresholds",
               "n": int(flagged.sum()), "n_train_mhs": int(len(df)), "thresholds": TH,
               "checkpoints": [os.path.basename(c) for c in CK], "quantiles": [round(float(x), 5) for x in q]},
              open(OUT, "w"), indent=1)
    print(f"wrote {OUT}: n={int(flagged.sum())} of {len(df)} train MHS comments; median {np.median(ref):.3f}")


if __name__ == "__main__":
    main()
