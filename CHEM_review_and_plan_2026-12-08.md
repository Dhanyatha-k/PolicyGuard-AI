# CHEM: review of code, data and results, plus a prioritized plan (8 Dec 2026)

Everything in this review was read-only. The only new files are `inspect_cache2.py` (read-only diagnostic) and this report. No training was run, and no checkpoint, cache, dataset, backup or result was changed.

## 1. Current best models (as recorded, not re-measured)

| Model | File | Split used | Acc | AUROC | Note |
|---|---|---|---:|---:|---|
| **Fusion V4 (best text-image)** | `model/checkpoints/best_text_image_fusion_v4.pt` | Kaggle dev (500) | 63.6% @ thr 0.055 | 0.706 | The checkpoint (by AUROC) and the threshold (by F1) were both chosen on this same 500-item dev, so the numbers are optimistic |
| Fusion V3 on V4 dev | `best_text_image_fusion.pt` | Kaggle dev (500) | 66.8% @ thr 0.05 / 59.4% @ 0.50 | 0.708 | From `text_image_fusion_v4_dev_evaluation.json` |
| **Best GAT: V5** | `best_gat_v5.pt` | Kaggle dev (500) | 59.2% | 0.637 | V6 is similar (59.0%, 0.634) |
| Baseline GAT | `baseline_gat_lr001_dropout03.pt` | test_seen+test_unseen (2593) | 58.9% @ 0.35 / 47.0% @ 0.17 | 0.637 | See the warning in section 3 |

Note: `results.json` stores the V4 AUROC as 0.7057. The handover's 70.57% is the same number.

## 2. inspect_cache2.py findings (actual output)

Script: `inspect_cache2.py` (new, read-only). Command: `.venv\Scripts\python.exe inspect_cache2.py`

**Cache provenance.** All 8,500 V4 train keys and all 500 V4 dev keys match the **Kaggle** `train.jsonl` and `dev.jsonl` on E:. This means V4 was trained with phase-1 (Kaggle) labels. No graphs were skipped.

**What the extra nodes are.**
- Node `text_0` holds a RoBERTa-base mean-pooled embedding, 768-d.
- Node `image_0` holds a CLIP ViT-B/32 image embedding: 512-d, zero-padded to 768.
- Node `text_1` is added when toxic-bert flags the text (almost always "harassment_bullying").
- Node `image_1` is added when CLIP zero-shot picks a "harmful" policy concept such as child_safety, weapons_threat or sexual_exploitation. These concepts fire on many safe memes.
- **In 7,128 of 7,128 train graphs (and 395 of 395 dev graphs), the extra nodes are exact copies of the base node features.** They add no new feature information. Their confidence and category live only in `node_meta`, which the GAT never sees.

**Edge direction.**
- 0 of 36,067 train edges have a reverse edge. Every edge runs one way, from a lower index to a higher index.
- `text_0` never receives a message in any of the 8,500 graphs. So the text node is never updated with image information.
- Edge-type counts: co_occurrence 5,814, semantic_reference 16,679, target_pointing 754, harmful_pattern 12,820. There are no temporal edges.

**Dataset overlap (ids normalized: Kaggle stores ints, the repo stores zero-padded strings).**

| Pair | Shared ids | Label disagreements | Text differences |
|---|---:|---:|---:|
| K_train vs R_train | 8,500 (identical sets) | **823 (9.7%)** | 0 |
| K_dev vs R_dev_seen | 500 (identical) | 3 | 0 |
| K_test vs R_test_seen | 1,000 (identical) | n/a (Kaggle test has no labels) | 0 |
| K_dev vs R_dev_unseen | 400 | 0 | 0 |
| R_dev_seen vs R_dev_unseen | 400 | 0 | 0 |

- No id in any train file appears in any dev or test file. **R_test_unseen (2,000) shares no ids with anything.**
- The repo is the phase-2 release: it relabeled 823 training memes and **includes labels for the Kaggle "unlabelled" test** (= test_seen).

**Images per split.**

| Split | Images present |
|---|---:|
| K_train | 8,500 / 8,500 |
| K_dev | 500 / 500 |
| K_test | 1,000 / 1,000 |
| R_train | 8,500 / 8,500 |
| R_dev_seen | 500 / 500 |
| R_dev_unseen | **514 / 540** |
| R_test_seen | 1,000 / 1,000 |
| R_test_unseen | **1,593 / 2,000** |

There are 10,000 PNG files on E: and 11,707 in the repo `img` folder.

## 3. What the existing audit, evaluate and threshold scripts did (so we don't repeat them)

- `audit_hm_split.py` audits the repo copy (hashes and text). `audit_feature_baseline.py` runs logistic regression on cached features. `audit_text_image_mlp.py` is an MLP baseline. `audit_train_val_gap.py` measures the GAT train/val gap. `audit_text_image_threshold.py` scans GAT thresholds on the v3 caches. `analyze_v7.py` scans V7 thresholds on V4 dev. `evaluate_fusion_v4.py` evaluates the V3 checkpoint on V4 dev.
- `tune_threshold.py` and `evaluate_validation_threshold.py` pick a threshold on v3 dev. That dev was built from dev_seen + dev_unseen with 1,014 graphs, **so 400 memes were counted twice**.
- **Problem:** `evaluate_thresholds.py` scans thresholds on the **test** cache and wrote `threshold_comparison.csv`. The validation-selected threshold (0.17) gives **47.0%**. The 58.9% figure comes from threshold 0.35, and no validation file shows where 0.35 came from. **Treat 58.9% as not test-clean.** The clean figure is 47.0% accuracy, AUROC 0.637.

## 4. Main reasons accuracy is limited (evidence-based)

1. **Weak, unaligned features.** RoBERTa mean-pooling (not fine-tuned) and CLIP ViT-B/32 live in different embedding spaces. Memes need joint text-image meaning. The Hate-CLIPper paper reports that non-CLIP encoders scored below 0.59 AUROC and frozen CLIP features reached about 0.86.
2. **The graph adds almost nothing.** The extra nodes are copies of the base features, the edges run one way only, and the text node never receives anything. The graph only adds node counts and edge types, which come from noisy zero-shot and toxic-bert flags. This is why the GAT (about 0.63 AUROC) sits below plain fusion (about 0.71).
3. **Evaluation noise and optimism.** The checkpoint and threshold are both chosen on the same 500 dev memes, where ±1 SD is about ±2.2% accuracy. Thresholds were chosen by F1, which pushes them very low (0.05–0.17) and hurts accuracy. Class weights plus label smoothing shift the probabilities.
4. **Label version.** Training used phase-1 labels, but the labelled test sets are phase-2, and 9.7% of training labels changed between the two.
5. **Overfitting.** Training loss keeps falling while dev AUROC plateaus by epoch 13 (about 0.9M parameters for 8.5k samples).

## 5. Realistic ceiling (published, to be cited from the papers)

- Human accuracy is **84.7%** on the test set (Kiela et al. 2020). Their best baseline (VisualBERT-COCO) reached about 69.5% accuracy and 0.754 AUROC.
- The 2020 challenge winners (large VL-transformer ensembles) reported roughly **73% accuracy and 0.845 AUROC** on test_unseen (Zhu 2020, arXiv 2012.07788). Check the exact table before citing.
- Hate-CLIPper (2022) reports **0.858 AUROC** using frozen CLIP ViT-L/14 features. Its accuracy figure was not checked here.
- **So 80%+ accuracy would beat every published system I know of and approach the human score. A defensible, realistic target on CPU is about 68–74% accuracy and 0.78–0.85 AUROC on test_unseen. That is a target, not a promise.**

## 6. Prioritized plan (nothing runs until you approve)

**P0. Fix the evaluation protocol (no training).**
- Labels: use the repo's phase-2 labels.
- Train on R_train.
- Validate on R_dev_seen plus the 140 dev_unseen memes that aren't in dev_seen (640 total). Use this set for checkpoint, threshold and hyperparameter choices.
- Final held-out tests: **R_test_unseen** (primary) and R_test_seen. Each is evaluated once, at the end.
- Select the threshold by **validation accuracy** (the target metric), and also report results at 0.5.
- The V4 cache rows map one-to-one onto the Kaggle train order, so the 823 relabels can be applied by id with no re-encoding.
- Before testing, try to recover the 407 missing test_unseen images and the 26 missing dev_unseen images. Otherwise, report coverage.

**P1. Cheap feature check (about 10 min CPU).** Add a CLIP ViT-B/32 *text* embedding (same space as the existing image feature) and rerun Fusion with the P0 protocol. This tests the "alignment" hypothesis before spending compute.

**P2. Main upgrade: frozen CLIP ViT-L/14 features plus Hate-CLIPper-style fusion.**
- Precompute image and text embeddings once into a NEW folder, `E:\policy-guard-data\clip_l14_features_v1`. Expect a few hours on CPU; I'll time 50 images first.
- Train a small projection, then an elementwise-product (or outer-product) fusion head, then an MLP. Save as `fusion_v5_clipL`.
- This is the most promising single step.

**P3. Reduce variance.** Run 5 seeds, report mean ± SD, and use a seed or feature ensemble. Add temperature scaling on validation only if calibration plots justify it.

**P4. Make the graph meaningful (CHEM concept).**
- Write a new V5 cache at `chem_graph_cache_v5`, built from CLIP-L features.
- Make edges bidirectional.
- Give the extra nodes real features (the CLIP text embedding of the concept prompt, plus confidence) instead of copies.
- Optionally add caption or entity nodes.
- Compare it with P2 under the same protocol. The graph's main value may be explainability rather than raw accuracy, and that is a fair claim for the report.

**P5. Fair comparison table.** Text-only, image-only, concatenation, Fusion V4, Fusion V5-CLIP-L and the graph model, all on the same splits.

## 7. Results log (new entries)

| Date | Experiment | Data/split | Threshold | Metrics |
|---|---|---|---|---|
| 2026-12-08 | inspect_cache2.py (diagnostic, no model) | V4 caches; K_* and R_* jsonl | n/a | See section 2 |
