# E1 (SupCon + regularisation) and E2 (gated ALIGN): results, 8 Dec 2026

## Setup

- **Scripts:** `chem_eval/e_common.py`, `run_e1_supcon.py`, `run_e2_gated.py`.
- **Outputs:** saved to `model/checkpoints/e1_supcon/` and `model/checkpoints/e2_gated/` (new folders). JSON summaries, out-of-fold predictions and seed checkpoints are kept there.
- **Baseline:** the P3 ALIGN ensemble, left untouched. The new code reproduces P3 seed 42 exactly (maximum probability difference 6e-8).
- **Data:** train with frozen CLIP ViT-L/14 features. **No test split was read.**
- **Config selection:** 5-fold stratified CV inside train, using a rule fixed in advance: highest out-of-fold (OOF) accuracy.
- **Final models:** 3 seeds on the full train set. Checkpoints were chosen by val AUROC and thresholds by val accuracy, the same protocol as the baseline.
- **Validation subsets:**
  - **val614** = every val meme that has an image.
  - **dev_seen500** = the balanced subset. It uses the threshold chosen on val614, not its own.

## E1: 5-fold CV inside train (OOF = out-of-fold predictions on all 8,500 train memes)

| Config | Fold accuracies (fold-optimal threshold) | OOF acc | OOF AUROC | OOF ECE |
|---|---|---:|---:|---:|
| c0 original ALIGN (reference) | .821 .817 .814 .816 .809 | 0.8120 | 0.871 | 0.124 |
| c1 noise σ=0.02 | .815 .817 .808 .821 .802 | 0.8098 | 0.868 | 0.097 |
| c2 SupCon λ=0.1 | .821 .820 .812 .819 .805 | 0.8132 | 0.858 | 0.081 |
| **c3 SupCon λ=0.3 (selected)** | .820 .818 .815 .818 .809 | **0.8138** | 0.868 | 0.114 |
| c4 SupCon 0.1 + noise | .821 .812 .804 .818 .805 | 0.8111 | 0.868 | 0.086 |
| c5 SupCon 0.3 + noise | .823 .814 .802 .820 .807 | 0.8122 | 0.869 | 0.075 |
| c6 SupCon 0.3 + noise + stronger dropout/WD | .820 .815 .799 .818 .809 | 0.8100 | 0.869 | 0.068 |

All configs fall within ±0.4 points of each other, which is below the fold-to-fold spread of about 1 point. **In CV, no E1 change is meaningfully better than plain ALIGN.** Noise and SupCon do lower the in-train ECE, from 0.124 to as low as 0.068.

## E2: 5-fold CV inside train

| Config | Fold accuracies | OOF acc | OOF AUROC | OOF ECE |
|---|---|---:|---:|---:|
| g1 gated, text and image residuals | .801 .814 .772 .788 .796 | 0.7904 | 0.848 | 0.082 |
| **g2 gated, image residual only (selected)** | .817 .813 .796 .805 .799 | **0.8042** | 0.850 | 0.139 |
| g3 g1 + stronger regularisation | .798 .815 .774 .789 .790 | 0.7898 | 0.850 | 0.073 |

**All gated variants are worse than plain ALIGN in CV (0.812).**

## Validation results (3 seeds, then the 3-seed ensemble)

Individual seeds, at each seed's own val threshold:
- **Original ALIGN:** 73.8 / 73.6 / 73.8 %
- **E1:** 74.3 / 73.3 / 73.5 %
- **E2:** 73.3 / 74.3 / 73.5 %
- E2's per-seed thresholds jump between 0.01 and 0.68, which makes it unstable.

**val614:**

| Model | Thr | Acc | Prec | Rec | F1 | AUROC | Acc @ 0.50 | Confusion [[TN,FP],[FN,TP]] | ECE | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Original ALIGN | 0.15 | **74.10%** | .702 | .619 | .658 | **0.799** | 72.96% | [[302,65],[94,153]] | 0.216 | 0.232 |
| E1 SupCon 0.3 | 0.14 | 73.94% | .693 | .632 | .661 | 0.795 | 72.80% | [[298,69],[91,156]] | 0.206 | 0.230 |
| E2 gated (image) | 0.56 | 73.78% | .769 | .498 | .604 | 0.786 | 73.29% | [[330,37],[124,123]] | 0.223 | 0.237 |

**dev_seen500 (balanced subset):**

| Model | Thr | Acc | Prec | Rec | F1 | AUROC | Acc @ 0.50 | Confusion [[TN,FP],[FN,TP]] | ECE | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Original ALIGN | 0.15 | **72.0%** | .769 | .619 | .686 | **0.801** | 69.0% | [[207,46],[94,153]] | 0.253 | 0.267 |
| E1 SupCon 0.3 | 0.14 | 72.0% | .761 | .632 | .690 | 0.798 | 69.0% | [[204,49],[91,156]] | 0.244 | 0.262 |
| E2 gated (image) | 0.56 | 70.0% | .826 | .498 | .621 | 0.792 | 69.6% | [[227,26],[124,123]] | 0.257 | 0.270 |

## Are the differences real? (paired against the original ALIGN, same memes)

| Comparison | Acc diff (95% bootstrap CI) | AUROC diff (95% CI) | McNemar (new right / old right, p) |
|---|---|---|---|
| E1, val614 | −0.16 pts (−1.5 to +1.1) | −0.004 (−0.010 to +0.001) | 7 / 8, p = 1.00 |
| E1, dev_seen500 | 0.00 pts (−1.4 to +1.4) | −0.003 (−0.009 to +0.003) | 7 / 7, p = 1.00 |
| E2, val614 | −0.33 pts (−2.9 to +2.6) | −0.013 (−0.030 to +0.005) | 37 / 39, p = 0.91 |
| E2, dev_seen500 | −2.0 pts (−5.0 to +1.0) | −0.008 (−0.028 to +0.012) | 28 / 38, p = 0.27 |

**Conclusion: neither E1 nor E2 improves on the original ALIGN.**
- E1 changes only 15 predictions out of 614, so it is essentially the same model.
- E2 is slightly worse. It trades recall for precision and is unstable across seeds.
- Every difference is within sampling variation.
- **E1+E2 was not run.** Combining them is not justified, because neither helped on its own.

## Calibration and identity words

**Calibration (val614, original ALIGN).**
- 387 memes get p < 0.1 (mean 0.009), yet **23.5% of them are harmful**.
- 90 memes get p > 0.9 (mean 0.979), and 86.7% of those are harmful.
- So the main failure is **confident "safe" predictions on harmful memes**, not miscalibration of the confident-harmful side.
- SupCon and noise improved ECE inside train, but not on val (0.206 vs 0.216). This points to a shift between train and val, discussed in the next section.

**Identity words.** These are 102 val memes containing identity terms (list in `e_common.IDENTITY`).

| Model | Acc, with identity term | FP rate, with term | FP rate, without term | FN rate, without term |
|---|---:|---:|---:|---:|
| ALIGN | 64.7% | 0.50 | 0.13 | 0.43 |
| E1 | 68.6% | 0.48 | 0.14 | 0.43 |
| E2 | 72.5% | 0.24 | 0.08 | 0.55 |

- E2's lower false-positive rate on identity memes comes mostly from predicting "harmful" less often overall. Its recall falls from 0.62 to 0.50, so this is a threshold effect, not a removed shortcut.
- The identity shortcut is real: 50% FP vs 13% FP. **E1 did not remove it.**

## Key finding: cross-validation inside train does not predict validation

- **Every config scores about 79–81% in train-CV but about 74% on val.** That is a gap of about 7 points.
- Hateful Memes dev and test were deliberately built with "benign confounders": the same text with a harmless image, or the reverse. Train contains near-duplicate templates across folds, so CV inside train is easier and rewards different things.
- **Head-level tweaks now move val by less than the noise** (±1.5–3 points).
- The remaining errors (image-borne hate, obfuscated slurs, identity-word shortcut) need **new information**, not a different head on the same pooled CLIP vectors.

## Status

- No further experiments were started.
- The original ALIGN ensemble remains the best model: **val614 74.1% / AUROC 0.799; dev_seen500 72.0% / 0.801**.
- The test sets are still untouched.
