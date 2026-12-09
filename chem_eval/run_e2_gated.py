"""
CHEM - run_e2_gated.py   (E2: gated ALIGN fusion - keeps gated unimodal evidence next to the ALIGN product)

Fused vector = [ t*i , g_t * t , g_i * i ]   (both residuals)   or   [ t*i , g_i * i ]  (image only)
with sigmoid gates computed from [t, i, t*i]. Everything else identical to the P3 ALIGN head.
No SupCon / noise here (E1 changes are kept separate, as required).

Step A: 5-fold stratified CV inside TRAIN for the configs in GRID (c0 = original ALIGN reference).
        Selection rule fixed in advance: highest OOF accuracy, ties by OOF AUROC, among the
        GATED configs (c0 is only the reference).
Step B: selected gated config, 3 seeds on full train, val-AUROC checkpoint, val-accuracy threshold,
        3-seed ensemble; val614 + dev_seen500, calibration, identity words, bootstrap/McNemar vs ALIGN.

New files only under model/checkpoints/e2_gated/. Test splits are never read.

    .venv\\Scripts\\python.exe -m chem_eval.run_e2_gated
"""

from __future__ import annotations

import os
import time

import numpy as np
import torch

from chem_eval import e_common as E
from chem_eval.protocol import _append_log, bootstrap_ci, choose_threshold_on_val, compute_metrics, report_validation

OUT = os.path.join(E.CK, "e2_gated")
GRID = {
    "g1_gated_both": {"gated": True},
    "g2_gated_image_only": {"gated": True, "image_residual_only": True},
    "g3_gated_both_strongreg": {"gated": True, "drop_pre": 0.5, "weight_decay": 1e-3},
}


def main():
    os.makedirs(OUT, exist_ok=False)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    d = E.load_train_val()

    cv = {}
    for name, over in GRID.items():
        t0 = time.time()
        c = dict(E.BASE, **over)
        res, oof = E.cross_validate(c, d)
        res["config"] = c
        res["minutes"] = round((time.time() - t0) / 60, 1)
        cv[name] = res
        np.save(os.path.join(OUT, f"cv_oof_{name}.npy"), oof)
        print(f"[CV] {name}: OOF acc={res['oof_acc']:.4f} (thr {res['oof_thr']:.2f}) acc@0.50={res['oof_acc@0.50']:.4f} "
              f"AUROC={res['oof_auroc']:.4f} ECE={res['oof_ece']:.3f} folds_acc="
              f"{[round(f['acc@fold_thr'], 4) for f in res['folds']]} ({res['minutes']} min)", flush=True)
    E.dump(os.path.join(OUT, "cv_results.json"), cv)
    chosen = max(cv, key=lambda k: (round(cv[k]["oof_acc"], 4), cv[k]["oof_auroc"]))
    print(f"[CV] selected: {chosen}", flush=True)

    c = dict(E.BASE, **GRID[chosen])
    probs = []
    for s in (42, 43, 44):
        model, ep, hist = E.train_model(c, s, d["tt"], d["ti"], d["ty"], d["vt"], d["vi"], d["vy"])
        p = E.predict(model, d["vt"], d["vi"])
        probs.append(p)
        rep = report_validation(f"E2_{chosen}_seed{s}", d["vy"], p, dict(c, seed=s, best_epoch=ep, cv_selected=chosen))
        path = os.path.join(OUT, f"e2_{chosen}_seed{s}.pt")
        if os.path.exists(path):
            raise SystemExit(f"{path} exists")
        torch.save({"model_state_dict": model.state_dict(), "config": c, "val_prob": p, "best_epoch": ep,
                    "val_threshold_record": rep["val_selected"], "history": hist}, path)
        print(f"[E2] seed {s}: best_epoch={ep} val acc={rep['val_selected']['accuracy']:.4f} "
              f"(t={rep['val_selected']['threshold']:.2f}) AUROC={rep['val_selected']['auroc']:.4f}", flush=True)

    ens = np.mean(probs, axis=0)
    ens_rep = report_validation(f"E2_{chosen}_ENSEMBLE3", d["vy"], ens, dict(c, ensemble="mean of 3 seeds"))
    t_new = ens_rep["val_selected"]["threshold"]
    ds = d["v_dev_seen"]
    m_ds = compute_metrics(d["vy"][ds], ens[ds], t_new)
    m_ds["selected_on"] = "val"
    _append_log(f"E2_{chosen}_ENSEMBLE3", "val_dev_seen_subset", {"threshold_from": "val614"}, m_ds,
                compute_metrics(d["vy"][ds], ens[ds], 0.5), bootstrap_ci(d["vy"][ds], ens[ds], t_new))

    base = np.mean(E.baseline_val_probs(), axis=0)
    t_base = choose_threshold_on_val(d["vy"], base)["threshold"]
    summary = {
        "selected_config": chosen, "config": c,
        "seeds": [{"seed": s, **{k: v for k, v in E.full_report(d["vy"], p, choose_threshold_on_val(d["vy"], p)["threshold"],
                                                                 ds)["val614"].items() if k != "calibration"}}
                  for s, p in zip((42, 43, 44), probs)],
        "ensemble": E.full_report(d["vy"], ens, t_new, ds),
        "baseline_align_ensemble": E.full_report(d["vy"], base, t_base, ds),
        "identity_e2": E.identity_analysis(d["vy"], ens, t_new, d["v_text"]),
        "identity_baseline": E.identity_analysis(d["vy"], base, t_base, d["v_text"]),
        "vs_baseline_val614": E.compare(d["vy"], ens, t_new, base, t_base),
        "vs_baseline_dev_seen500": E.compare(d["vy"][ds], ens[ds], t_new, base[ds], t_base),
    }
    E.dump(os.path.join(OUT, "e2_summary.json"), summary)
    print("[E2] ensemble val614:", {k: summary["ensemble"]["val614"][k] for k in ("threshold", "accuracy", "auroc")})
    print("[E2] vs baseline:", summary["vs_baseline_val614"])


if __name__ == "__main__":
    main()
