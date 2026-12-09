# Diagnostics for the P3 ALIGN model (8 Dec 2026)

**Scope:** validation only. No test split was read, nothing was trained (except the throw-away linear probes described in 2b), and no existing file was changed. Script: `chem_eval/diagnose_align_p3.py`, which is read-only. Raw output was kept outside the repo.

## Task 1: verify the current result

| | Own val threshold | Acc at own threshold | Acc @ 0.15 | Acc @ 0.50 | AUROC | Best epoch |
|---|---:|---:|---:|---:|---:|---:|
| seed 42 | 0.09 | 73.78% | 73.29% | 71.99% | 0.789 | 14 |
| seed 43 | 0.09 | 73.62% | 72.96% | 72.15% | 0.795 | 12 |
| seed 44 | 0.33 | 73.78% | 73.45% | 72.48% | 0.797 | 11 |
| **3-seed ensemble** (mean probability) | **0.15** | **74.10%** | 74.10% | 72.96% | **0.799** | – |

- **74.1% is the ensemble result**, not a single seed. Each seed scores 73.6–73.8% at its own threshold, or 73.0–73.5% at a shared 0.15.
- **How 0.15 was chosen:** `chem_eval.protocol.choose_threshold_on_val` tries thresholds 0.01–0.99 in steps of 0.01 and keeps the one with the **highest validation accuracy**. Ties go to the threshold closest to 0.5. It does not optimise F1 or any other metric.
- Ensemble confusion matrix at 0.15 is [[302, 65], [94, 153]]: precision 0.702, recall 0.619, F1 0.658.
- **The threshold barely matters.** Accuracy stays between 72.6% and 74.1% for any threshold from 0.10 to 0.50. The gain from 0.15 over 0.50 is 1.1 points (7 memes), which is within noise.
- **Probabilities are badly over-confident.** The median safe meme scores 0.001, the median harmful meme 0.47, and the worst errors sit at p ≈ 0.99 or p ≈ 0.000. The model also predicts harmful less often than the base rate: mean probability 0.26, versus 0.355 in train and 0.40 in val. Combined with early best epochs (11–14), this points to over-fitting, not a threshold problem.

## Task 2: error analysis

**2a. Errors at 0.15: 65 false positives, 94 false negatives.** The full lists are in the script output. Typical cases:
- **Confident false positives (p > 0.95) contain identity words.** Examples: "jewish", "gay", "muslim", "asian", "white", "wife/husband", plus benign "dishwasher / sandwich maker" templates. The model has learned *identity word, therefore hateful*. Benign confounders (same text with a harmless image) are what the dataset was built to test.
- **Confident false negatives (p ≈ 0.000) have neutral-looking text where the hate comes from the image or from world knowledge.** Examples: "a group of men", "the original scarecrow", "the book about terrorism". Others are obfuscated slurs (for example a stretched spelling of "coon") or subtle sarcasm. Pooled CLIP features cannot see these.
- **Short texts are harder.** Accuracy is 71.2% for 0–7 words, 74.3% for 8–14 words and 79.8% for 15+ words.
- **Composition of val.** The 114 extra dev_unseen memes (with images) are **all safe**, and so are the 26 without images. On the balanced dev_seen part alone (500 memes), the ensemble scores 72.0% accuracy and 0.801 AUROC. Use that subset as a second, class-balanced val number from now on.

**2b. Text-only, image-only and multimodal comparison.** These are logistic-regression probes on frozen ViT-L/14 features, with fixed C = 1, fit on train and scored on val with images (614):

| Features | Val AUROC | Acc @ val threshold | Acc @ 0.50 |
|---|---:|---:|---:|
| Text only (CLIP) | 0.636 | 62.4% | 62.1% |
| Image only (CLIP) | 0.703 | 67.1% | 66.0% |
| Concat [text, image] | 0.712 | 66.5% | 64.8% |
| Product text×image (linear) | 0.559 | 59.8% | 59.8% |
| **ALIGN head ensemble (non-linear)** | **0.799** | **74.1%** | 73.0% |

- The image carries more signal than the text.
- Linear concatenation adds little.
- The learned non-linear cross-modal interaction adds about **+0.09 AUROC** over the best single modality, so the multimodal part is doing real work.

**2c. The 433 missing images.**
- **Val:** all 26 memes without images are safe, so excluding them raises the harmful rate from 38.6% to 40.2%. Majority-class accuracy is 59.8% on 614 memes versus 61.4% on 640.
- **Text-only fallback:** the text-only probe would get 22 of the 26 right (84.6%).
- **test_unseen:** 407 of 2,000 are missing (257 safe, 150 harmful). The safe share is 63.1% among the missing and 62.3% among those with images, almost the same, so excluding them should not distort the test score much. The headline number will cover 79.7% of test_unseen, and the report must say so.
- **Option (decide before testing):** also report a "full 2,000" figure that uses a text-only fallback for the missing images.

## Task 3/4: architecture ideas

**1. Bidirectional cross-modal attention**
- **Expected benefit:** uncertain, perhaps +0–2 points. Token-level models such as VisualBERT (about 0.75 AUROC) did not beat pooled CLIP plus a head.
- **Compute:** high. It needs **token-level** features (256 image patches and 77 text tokens per meme), which means about 5 more hours of extraction and about 8 GB in fp16. Training takes minutes per epoch.
- **Over-fitting risk:** high, because of many attention parameters and only 8.5k examples.
- **Changes needed:** a new extractor, plus a 1–2 layer co-attention block.
- **Cache reuse:** **No.** The current cache holds one pooled vector per modality, so attention over it is meaningless.

**2. Gated multimodal fusion**
- **Expected benefit:** small, perhaps +0–1 point. Our gated model on the same features already scored 0.749, versus 0.799 for ALIGN.
- **Compute:** low, about 20 minutes for 3 seeds.
- **Over-fitting risk:** low to medium.
- **Changes needed:** add a learned gate between the ALIGN product and the unimodal projections.
- **Cache reuse:** yes.

**3. RoBERTa fine-tuning**
- **Expected benefit:** low. Text is the weakest modality. RoBERTa features already scored below CLIP text in P1, and they sit outside CLIP's shared space. Hate-CLIPper reports non-CLIP encoders below 0.59 AUROC.
- **Compute:** medium to high. Roughly 20–40 minutes per epoch on CPU, about 2 hours in total; this is an estimate that has not been timed.
- **Over-fitting risk:** high, with 125M parameters and 8.5k examples.
- **Changes needed:** a new end-to-end text tower.
- **Cache reuse:** text no, image yes.

**4. CLIP ViT-L/14 fine-tuning**
- **Expected benefit:** likely negative here. Hate-CLIPper reports that unfrozen CLIP drops below 0.63 AUROC.
- **Compute:** **not feasible on this laptop.** The forward pass alone takes 1.35 s per meme, so an image-tower epoch would be roughly 9–10 hours, and optimizer memory for 428M parameters is about 7 GB or more.
- **Over-fitting risk:** very high.
- **Changes needed:** a full end-to-end pipeline.
- **Cache reuse:** **No.**

**5. Supervised contrastive auxiliary loss**
- **Expected benefit:** modest, perhaps +0–2 points. It targets the over-confidence and identity-word shortcut seen in Task 2 by pulling same-label fused embeddings together.
- **Compute:** low, about 20–30 minutes for 3 seeds.
- **Over-fitting risk:** low to medium.
- **Changes needed:** a projection head on the ALIGN fused vector, plus a SupCon term added to the BCE loss.
- **Cache reuse:** yes.

## Recommendation: the two most promising experiments (not started)

**E1. Regularised ALIGN with a supervised-contrastive auxiliary loss** (idea 5 plus regularisation)
- **Add a SupCon term** on the fused vector.
- **Feature-level regularisation:** Gaussian noise or mixup on embeddings, plus slightly stronger dropout. This aims to fix the over-confidence and the early best epochs.
- **Tune with 5-fold CV inside train**, so the 614-meme val set is not over-used. Val confirms once.
- **Cost:** about 1–1.5 hours on CPU in total. Cache reused.

**E2. Gated ALIGN fusion**
- **Change:** keep the ALIGN product and add gated unimodal residuals (text and image projections, weighted by a learned gate).
- **Why:** the image-only probe is strong (0.703), and plain ALIGN can lose unimodal evidence.
- **Cost:** about 30 minutes. Cache reused.

**Shared rules for both:**
- 3 seeds plus an ensemble.
- Report val (614) **and** the balanced dev_seen subset (500).
- Threshold chosen by val accuracy, with 0.50 also reported.
- New checkpoint names. Test sets untouched.

Cross-attention (idea 1) is the next option only if E1 and E2 plateau, because of its 5-hour re-extraction. Fine-tuning CLIP or RoBERTa is not recommended on this hardware.

**Honest expectation:** these may add 0–3 validation points. Published systems top out around 73–75% accuracy on test_unseen, so reaching 80% is still unlikely.
