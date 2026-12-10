"""
Parity check: the app's text-model wrapper vs the trainer's saved VALIDATION ensemble outputs.

Reads only the val split (dataset test splits are excluded by load_table, Hateful Memes tests never touched).
Recomputes features live for a random sample of val texts and compares the 3-seed ensemble probabilities
to predictions_v2/unified_mlp_v2_toxic_bert+roberta_base_val.pt. Writes nothing.

  .venv\\Scripts\\python.exe -m chem_app.tests.check_text_model_parity [--n 100]
"""
import argparse
import sys

import numpy as np
import torch

from chem_app import config
from chem_app.inference.text_model_inference import UnifiedTextModel
from chem_text.train_unified_text_v2 import load_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="texts per dataset")
    a = ap.parse_args()
    torch.set_num_threads(4)
    pv = torch.load(config.TEXT_MODEL_THRESHOLDS, map_location="cpu", weights_only=False)
    df = load_table()
    df = df[df.split == "val"]
    rng = np.random.default_rng(0)
    m = UnifiedTextModel()
    m.load()
    print("loaded in", m.status()["load_seconds"], "s")
    worst = {}
    for ds, uids, keys in (("tc", pv["uid_tc"], ("p3",)), ("mh", pv["uid_mh"], ("pb", "pt"))):
        pos = {u: i for i, u in enumerate(uids)}
        sub = df[df.ds == ds]
        sub = sub.iloc[rng.choice(len(sub), min(a.n, len(sub)), replace=False)]
        # trainer's texts were already normalised; feed them exactly (normalise is idempotent anyway)
        p3, pb, pt = m.predict_raw(sub.text.tolist(), normalise_text=False)
        live = {"p3": p3, "pb": pb, "pt": pt}
        idx = [pos[u] for u in sub.uid]
        for k in keys:
            ref = np.asarray(pv[k])[idx]
            d = np.abs(live[k] - ref)
            worst[f"{ds}:{k}"] = float(d.max())
            agree = None
            if k == "p3":
                agree = float((live[k].argmax(1) == ref.argmax(1)).mean())
            print(f"{ds} {k}: n={len(idx)} max|diff|={d.max():.2e} mean|diff|={d.mean():.2e}"
                  + (f" argmax agreement={agree:.3f}" if agree is not None else ""))
    ok = all(v < 1e-3 for v in worst.values())
    print("PARITY", "PASS" if ok else "FAIL", worst)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
