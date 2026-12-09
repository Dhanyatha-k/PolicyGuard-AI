"""
CHEM - VLM step 3 (LOCAL): score the downloaded Kaggle validation probabilities against the frozen ALIGN.

READS:  <run_dir>/train_seed{42,43,44}/val_probs_best.csv   (downloaded from the Kaggle Output tab)
        chem_splits_v1/val.jsonl (via protocol.load_split)   and the frozen P3 ALIGN val probabilities (read-only)
WRITES: model/checkpoints/vlm_qwen2vl2b_lora/results.json and results_summary.md   (new folder; refuses to overwrite)
        appends rows to CHEM_results_log.md (append-only, via protocol.report_validation)
NEVER touches test_seen / test_unseen.

Selection rules (validation only, fixed in advance):
  * checkpoint per seed = best val614 AUROC of p_head (chosen on Kaggle, recorded in the CSV's step column)
  * reported probability = p_head (classifier head); p_yesno is reported only as a diagnostic
  * threshold = val614 accuracy-maximising threshold (protocol.choose_threshold_on_val); dev_seen500 reuses it
  * ensemble = mean of the available seeds' p_head

Usage:  .venv\\Scripts\\python.exe -m chem_vlm.score_vlm_val --run_dir "E:\\policy-guard-data\\vlm_kaggle_outputs_v1"
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chem_eval import e_common as E                                    # noqa: E402
from chem_eval.protocol import choose_threshold_on_val, load_split, report_validation  # noqa: E402

OUT = os.path.join("model", "checkpoints", "vlm_qwen2vl2b_lora")


def read_csv(path, v_ids, v_y):
    with open(path, encoding="utf-8") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    assert set(rows) == set(v_ids), f"{path}: ids differ from val614 ({len(rows)} rows)"
    assert all(int(rows[i]["label"]) == y for i, y in zip(v_ids, v_y)), f"{path}: labels differ from val.jsonl"
    ph = np.array([float(rows[i]["p_head"]) for i in v_ids])
    py = np.array([float(rows[i]["p_yesno"]) for i in v_ids])
    step = int(next(iter(rows.values()))["step"])
    return ph, py, step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    args = ap.parse_args()
    if os.path.exists(OUT):
        sys.exit(f"{OUT} exists; refusing to overwrite.")

    val = load_split("val", require_image=True)                        # same 614 memes and order as ALIGN
    v_ids = [str(r["id"]) for r in val]
    vy = np.array([int(r["label"]) for r in val])
    v_text = [r["text"] for r in val]
    ds = np.array([r["source"] == "dev_seen" for r in val])
    assert len(vy) == 614 and ds.sum() == 500

    base = np.mean(E.baseline_val_probs(), axis=0)                      # frozen ALIGN ensemble (read-only)
    assert len(base) == 614
    t_base = choose_threshold_on_val(vy, base)["threshold"]

    seeds = {}
    for p in sorted(glob.glob(os.path.join(args.run_dir, "**", "train_seed*", "val_probs_best.csv"), recursive=True)):
        s = int(p.split("train_seed")[-1].split(os.sep)[0])
        seeds[s] = read_csv(p, v_ids, vy)
    assert seeds, f"no train_seed*/val_probs_best.csv found under {args.run_dir}"

    res = {"rules": __doc__.split("Selection rules")[1].split("Usage")[0].strip(),
           "baseline_align_ensemble": E.full_report(vy, base, t_base, ds),
           "identity_baseline": E.identity_analysis(vy, base, t_base, v_text), "seeds": []}
    for s, (ph, py, step) in seeds.items():
        rep = report_validation(f"VLM_qwen2vl2b_lora_seed{s}", vy, ph, {"seed": s, "best_step": step, "prob": "p_head"})
        res["seeds"].append({"seed": s, "best_step": step, "acc": rep["val_selected"]["accuracy"],
                             "thr": rep["val_selected"]["threshold"], "auroc_head": float(roc_auc_score(vy, ph)),
                             "auroc_yesno_diag": float(roc_auc_score(vy, py))})
    ens = np.mean([v[0] for v in seeds.values()], axis=0)
    name = f"VLM_qwen2vl2b_lora_ENSEMBLE{len(seeds)}"
    er = report_validation(name, vy, ens, {"ensemble": f"mean p_head of seeds {sorted(seeds)}"})
    t_new = er["val_selected"]["threshold"]
    res["ensemble"] = {"seeds": sorted(seeds), "report": E.full_report(vy, ens, t_new, ds),
                       "identity_words": E.identity_analysis(vy, ens, t_new, v_text),
                       "vs_align_val614": E.compare(vy, ens, t_new, base, t_base),
                       "vs_align_dev_seen500": E.compare(vy[ds], ens[ds], t_new, base[ds], t_base)}
    os.makedirs(OUT)
    E.dump(os.path.join(OUT, "results.json"), res)

    def line(nm, r):
        return (f"| {nm} | {r['threshold']:.2f} | {100*r['accuracy']:.2f}% | {r['precision']:.3f} | {r['recall']:.3f} | "
                f"{r['f1']:.3f} | {r['auroc']:.3f} | {100*r['acc@0.50']:.2f}% | {r['confusion_matrix']} |")
    b, n = res["baseline_align_ensemble"], res["ensemble"]["report"]
    md = ["# Qwen2-VL-2B LoRA vs frozen ALIGN (validation only)", "",
          "| Model / subset | Thr | Acc | Prec | Rec | F1 | AUROC | Acc@0.50 | Confusion [[TN,FP],[FN,TP]] |",
          "|---|---|---|---|---|---|---|---|---|",
          line("ALIGN, val614", b["val614"]), line(f"VLM ens{len(seeds)}, val614", n["val614"]),
          line("ALIGN, dev_seen500", b["dev_seen500"]), line(f"VLM ens{len(seeds)}, dev_seen500", n["dev_seen500"]), "",
          "Seeds: " + "; ".join(f"{x['seed']}: {100*x['acc']:.2f}% / AUROC {x['auroc_head']:.3f} (yes/no diag "
                               f"{x['auroc_yesno_diag']:.3f}, step {x['best_step']})" for x in res["seeds"]), ""]
    for k in ("vs_align_val614", "vs_align_dev_seen500"):
        c = res["ensemble"][k]
        md.append(f"- {k}: acc {100*c['acc_diff']:+.2f} pts (95% CI {100*c['acc_diff_95ci'][0]:+.1f} to "
                  f"{100*c['acc_diff_95ci'][1]:+.1f}); AUROC {c['auroc_diff']:+.3f} (CI {c['auroc_diff_95ci'][0]:+.3f} to "
                  f"{c['auroc_diff_95ci'][1]:+.3f}); McNemar {c['mcnemar_new_right_base_wrong']}/"
                  f"{c['mcnemar_base_right_new_wrong']}, p = {c['mcnemar_p']:.3f}")
    for nm, idr in (("ALIGN", res["identity_baseline"]), ("VLM", res["ensemble"]["identity_words"])):
        md.append(f"- Identity words, {nm}: FP rate with {idr['with_identity_word']['false_positive_rate']:.3f} / "
                  f"without {idr['without']['false_positive_rate']:.3f}; FN rate with "
                  f"{idr['with_identity_word']['false_negative_rate']:.3f} / without {idr['without']['false_negative_rate']:.3f}")
    with open(os.path.join(OUT, "results_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
