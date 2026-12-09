# E3a ALIGN+tags (CLIP zero-shot entity tags): results

**Where things are:**
- Code: `chem_eval/run_e3_tags.py`, with a copy in the experiment folder.
- Experiment folder: `model/checkpoints/e3_alignplus_tags/`. It holds `config.json`, `cv_results.json`, `results.json`, `run_log.txt`, and 6 seed checkpoints.
- Tags: `E:\policy-guard-data\e3_tags_v1\`, containing 67 prompts in 4 groups (identity 28, hate symbols 10, animals 9, objects/scenes 20).
- Run time: 30.6 min.

**What was kept fixed:**
- The original ALIGN, its checkpoints and the feature caches were only read.
- No test split was read, and BLIP was not downloaded.

## Feature-set choice (5-fold CV inside train only)

| Variant | Tags | OOF acc | OOF AUROC | Fold accuracies |
|---|---:|---:|---:|---|
| Original ALIGN (reference, same folds) | 0 | 0.8120 | 0.871 | .821 .817 .814 .816 .809 |
| A: all tags | 67 | 0.8104 | 0.866 | .821 .818 .804 .814 .812 |
| **B: no identity tags (selected)** | 39 | **0.8141** | 0.869 | .822 .822 .809 .811 .812 |

All three are within noise of each other.

## Validation (3-seed ensemble; dev_seen500 uses the val614 threshold)

| Model | Subset | Thr | Acc | Prec | Rec | F1 | AUROC | Acc @ 0.50 | Confusion [[TN,FP],[FN,TP]] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Original ALIGN (frozen)** | val614 | 0.15 | **74.10%** | .702 | .619 | .658 | **0.799** | 72.96% | [[302,65],[94,153]] |
| B no-identity tags (selected) | val614 | 0.20 | 73.94% | .685 | .652 | .668 | 0.790 | 72.48% | [[293,74],[86,161]] |
| A all tags | val614 | 0.49 | 73.45% | .750 | .510 | .607 | 0.784 | 73.13% | [[325,42],[121,126]] |
| **Original ALIGN (frozen)** | dev_seen500 | 0.15 | **72.0%** | .769 | .619 | .686 | **0.801** | 69.0% | [[207,46],[94,153]] |
| B no-identity tags | dev_seen500 | 0.20 | 72.2% | .752 | .652 | .698 | 0.793 | 69.2% | [[200,53],[86,161]] |
| A all tags | dev_seen500 | 0.49 | 69.8% | .808 | .510 | .625 | 0.787 | 69.4% | [[223,30],[121,126]] |

Individual seeds (accuracy at each seed's own val threshold):
- **A:** 73.0 / 74.8 / 72.8 %
- **B:** 73.5 / 73.1 / 73.8 %
- **ALIGN:** 73.8 / 73.6 / 73.8 %

**Significance (paired against ALIGN, same memes):**
- **B on val614:** accuracy −0.16 points (CI −2.1 to +1.8), McNemar p = 1.0. AUROC −0.009 (CI −0.020 to +0.001). **No difference.**
- **A on val614:** accuracy −0.65 points (CI −2.9 to +1.8), p = 0.68. **AUROC −0.015 (CI −0.025 to −0.006). This drop in ranking quality is significant.**
- **A on dev_seen500:** −2.2 points (CI −4.8 to +0.4), p = 0.14.

## Bias checks for identity tags

- **The data itself links identity tags to the harmful label.** In train, every identity tag correlates positively with "harmful". The strongest are "a muslim man" r = 0.21, "a refugee camp" 0.19, "a mosque" 0.18, "a white man" 0.18, "a middle eastern man" 0.18 and "a black man" 0.15. A model fed these tags can learn "this group appears, so it's hateful". That is the shortcut we want to avoid.
- **False positives on safe memes containing identity words:**

  | Model | FP rate with identity words | FP rate without |
  |---|---:|---:|
  | ALIGN | 0.50 | 0.13 |
  | B | 0.54 | 0.15 |
  | A | 0.30 | 0.09 |

  A's lower FP rate is **not** a fairness gain. A simply predicts "harmful" less often overall: recall drops from 0.62 to 0.51, and on images that strongly match an identity tag its FN rate rises from 0.34 to 0.46.
- **Ablation.** Setting A's identity tags to neutral at inference changes probabilities by only 0.012 on average and flips 8 of 614 predictions. So the identity tags add little information, but they do add the risk above.
- **Conclusion: do not use protected-identity tags as model inputs.** If tags are used at all, use variant B only.

## Verdict and captions recommendation

- **Tags do not improve on the frozen ALIGN.** The CV-selected variant B is statistically indistinguishable from it, and variant A is slightly worse.
- Explicit image entities give the model no new usable signal beyond what the CLIP image embedding already contains.
- **This is a negative result for the hypothesis behind captions.** BLIP-base captions are a richer, but still generic, description of the same image content.
- **My estimate:** the chance that BLIP-base captions add a significant gain (2+ points on 614 val memes) is low. **I don't recommend the full caption pipeline (about 4–6.5 h of captioning, 6–9 h end to end).**

**Two reasonable options:**
1. **Probe first (about 15 min, 1 GB download).** Caption 20 val memes and look at the caption quality before committing.
2. **Freeze the original ALIGN and run the one-time test on test_unseen and test_seen.** Report the negative E1/E2/E3 results as ablations. GPU-based VLM fine-tuning remains the only route with a realistic chance at the high 70s.
