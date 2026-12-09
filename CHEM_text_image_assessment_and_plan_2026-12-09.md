# CHEM text and image models: technical assessment and improvement plan (9 Dec 2026)

**Scope:** read-only. No code was changed, nothing was trained or downloaded, no checkpoint was touched, and no test file was opened. The only new files are this report and `CHEM_approachB_assessment_2026-12-09.md`. Every claim about the code below was checked in the source file named next to it. Every metric is on validation (val614 unless stated), taken from `CHEM_results_log.md` and the earlier reports.

---

## 0. The one-paragraph answer

The current system has **no separate text model and no separate image model**. It has one multimodal model (ALIGN) built on a shared CLIP ViT-L/14 encoder. On the dataset we have (Hateful Memes), "improve text and image separately, then combine" will most likely **lower** accuracy. The dataset was built so the label depends on the text–image *combination*, and our own probes show this: text-only 0.636 AUROC, image-only 0.703, ALIGN 0.799. I recommend **Approach C, weighted heavily towards A**. Keep ALIGN as the decision model and improve it with genuinely new information, either a GPU-trained vision-language model or higher-resolution CLIP features. Build text-only and image-only models as **measured baselines and explanation signals**, not as replacements. A real standalone text-only or image-only *product* detector needs datasets labelled for that task, and none of those are in the project yet.

---

## 1. Current text model architecture (verified)

**There is no standalone text model in the served system.**

| Item | What the code does | Source |
|---|---|---|
| Text encoder | OpenAI CLIP ViT-L/14 **text tower**: 12-layer transformer, 77-token limit, 768-d output, frozen | `chem_eval/extract_features_clipL14_resumable.py` L95–150 |
| Tokenisation | `clip.tokenize(text or "", truncate=True)`. Lower-cased BPE. Text beyond 77 tokens is **silently cut** | same, L149; `chem_app/inference/align_inference.py` L111 |
| Preprocessing | None beyond `.strip()`. No lower-casing, normalisation, emoji handling or de-obfuscation | `chem_app/api/main.py` `_clean_text` |
| Output | One L2-normalised 768-d vector per meme, cached in `E:\policy-guard-data\clip_l14_features_v1\{split}.pt` | extraction script |
| Training on text alone | Only the throw-away logistic probe in `diagnose_align_p3.py`. Nothing is saved or served | diagnostics report |

**Legacy, not served:** `encoders/text_encoder.py` uses RoBERTa-base mean-pooling plus `unitary/toxic-bert`. That was the V1–V7 GAT pipeline, trained on phase-1 labels. P1 found it weaker than CLIP text (A_roberta 0.706 vs B_cliptext 0.722 AUROC with the same head). `api/app.py` is the old backend and is also not used by `chem_app`.

## 2. Current image model architecture (verified)

**There is no standalone image model either.**

| Item | What the code does | Source |
|---|---|---|
| Image encoder | CLIP ViT-L/14 **vision tower** (24 layers, 14×14 patches, 224×224 input), frozen, 768-d L2-normalised | extraction script L156–160 |
| Preprocessing | CLIP's default: resize the short side to 224, **centre-crop 224×224**, normalise. RGBA and grayscale are converted to RGB | same |
| Missing image | Zero vector with `has_image=False`. These rows are **excluded** from training and evaluation | `train_hateclipper_p3.py` `load()` |
| Legacy | `encoders/image_encoder.py`: CLIP ViT-B/32 plus zero-shot "policy concept" prompts (GAT era, not served) | |

**Important for "image-only":** CLIP's vision tower partly **reads the caption printed on the meme**. So our "image-only" 0.703 is not text-free. Some of its signal is the same words the text tower sees.

## 3. How ALIGN uses them (shared encoder, separate towers)

- **One model, CLIP ViT-L/14**, with two towers (text and vision) trained by OpenAI to share one embedding space. Both towers are **frozen**. Features are extracted once and cached.
- **Head** (`HateClipperHead`, `train_hateclipper_p3.py`): text→Linear(768,1024)→Dropout; image→Linear(768,1024)→Dropout; L2-normalise both; **element-wise product** t⊙i (1024-d); then 2×[Linear 512, ReLU, Dropout 0.4] and Linear→1 logit.
  - Analogy: each of the 1,024 positions asks "do the text and the image agree on this concept?". The product is large only when *both* fire, which is how it captures meaning that comes only from the combination.
- **Training:** BCE (unweighted), AdamW lr 1e-4, wd 1e-4, batch 64, up to 30 epochs, early-stop patience 7, **checkpoint chosen by val AUROC**. 3 seeds (42/43/44); best epochs 11–14.
- **Ensemble and threshold:** mean of 3 seed probabilities, **threshold 0.15** picked by highest val accuracy (`chem_eval/protocol.py`).
- **Result:** val614 acc 74.1%, P 0.702, R 0.619, F1 0.658, AUROC 0.799 (95% CI for acc about 70.4–77.5%). On dev_seen500: 72.0% / 0.801.

## 4. How the backend predicts (verified in `chem_app`)

| Submission | What happens | Source |
|---|---|---|
| **Text + image** | ALIGN runs and returns a label, probability, seed probabilities, and a "probability without text" sensitivity check | `align_inference.py` `predict` |
| **Image only** | ALIGN runs with empty text `""`, and adds a warning that this is outside the validated setting | same, L132 |
| **Text only** | **Not analysed.** `/api/analyze/multimodal` returns `status: "not_analyzed"`, and `/api/analyze/text-image` returns 422 "image_required" | `chem_app/api/main.py` L146, L208 |
| Categories | None. There is no category head, and the app says so | `registry.py` |

So text-only is **unsupported**, and image-only is **unvalidated**.

## 5. Datasets, labels, splits (verified)

| Dataset | Location | Use for text? | Use for image? | Notes |
|---|---|---|---|---|
| Hateful Memes, phase-2 labels (protocol `chem_splits_v1`) | `E:\policy-guard-data\chem_splits_v1`, images in repo `data/hateful_memes/.../img` | Only as "meme text → meme label" | Only as "meme image → meme label" | **The label belongs to the pair, not to either modality** |
| Hateful Memes, Kaggle phase-1 copy | `E:\...\hateful_memes_kaggle` | No | No | 823 train labels differ from phase-2. **Do not mix.** Protocol v1 already uses phase-2 only |
| UCF-Crime | `data/datasets/ucf_crime`, `E:\...\ucf_crime` | No | Not for memes | Surveillance-video violence classes, used by Video GAT. Off-domain and off-label for hateful content |

**Split sizes (manifest):**
- train: 8,500 (5,481 safe / 3,019 harmful, 35.5% harmful)
- val: 640 (614 with images: 367 / 247, 40.2% harmful)
- test_unseen: 2,000 (1,593 with images)
- test_seen: 1,000

**Leakage and duplicates:**
- 0 shared ids between any pair of splits (manifest `pairwise_id_overlap`).
- 0 byte-identical images under different ids in train+val (integrity report, check "info").
- 0 train/val image-file overlap.
- `test_usage_ledger.json` **does not exist**, so no test split has ever been scored through the protocol. The test sets are clean.
- **Not leakage, but by design:** Hateful Memes reuses the *same text* or the *same background image* across different memes (the benign confounders). Near-duplicate templates also span train folds, which explains why train-CV (~81%) overstates val (~74%).

**Label compatibility:** there are no other text-labelled or image-labelled harm datasets in the project. Any text-only or image-only detector trained "properly" would need **new downloads** (see §7), and their label definitions ("toxic", "offensive", "NSFW", "violent") differ from Hateful Memes' "hateful = attack on a protected group". Per project rule 3, overlap and label mapping must be checked before mixing.

**Are the splits appropriate?** Yes, with two caveats.
1. val614 is small. ±1 SE is about ±1.8 points, so differences below about 3 points are noise; use paired tests (McNemar, bootstrap), as E1–E3 did.
2. The 114 extra dev_unseen val memes are **all safe**, so keep reporting dev_seen500 alongside val614.

## 6. Problems found in the current implementation

1. **Text-only input is not supported**, and image-only runs outside the validated setting (§4).
2. **Silent text truncation.** The app accepts 2,000 characters (`config.MAX_TEXT_CHARS`), but CLIP keeps only 77 tokens (roughly 50–60 words), with no warning. That is fine for memes but wrong for long posts.
3. **Centre-crop at 224 px** can cut off caption text at the top and bottom of tall memes and blurs small text. This is a likely cause of the "obfuscated slur" and "hate in the image" false negatives.
4. **Identity-word shortcut.** False-positive rate is 0.50 on safe memes with identity words, against 0.13 without. Not fixed by E1, E2 or E3.
5. **Over-confidence.** 23.5% of memes scored p < 0.1 are actually harmful. Mean predicted probability is 0.26, against a val base rate of 0.40.
6. **Val is slightly optimistic.** Checkpoint (AUROC), threshold (accuracy) and several configs were all chosen on the same 614 memes. The log already says so.
7. **Train-CV does not predict val** (about 7-point gap), so CV inside train cannot be the only selection tool.
8. **Legacy pipeline debt (not served):** GAT V1–V7, phase-1 labels, and `evaluate_thresholds.py`, which scanned thresholds on test. Leave it alone, and don't cite its numbers as test-clean.
9. **Head-level changes are exhausted.** E1 (SupCon), E2 (gating) and E3 (tags) all landed within noise of ALIGN. The frozen pooled CLIP vectors are the bottleneck, not the head.

## 7. Text detection: options and recommendation

**Analogy:** a text model reading only the meme caption is like judging a cartoon from its speech bubble alone. Sometimes the words are clearly abusive. Often they only become abusive next to the picture.

| Option | Expected effect on Hateful Memes | Cost | Verdict |
|---|---|---|---|
| Keep CLIP text tower (current) | probe 0.636 AUROC | none | Baseline |
| Logistic or MLP head on CLIP text, properly tuned | maybe 0.64–0.66 | minutes on CPU | **Do it as a measured baseline** |
| Fine-tune RoBERTa-base / DeBERTa-v3-base on meme text | literature text-only BERT is about 0.65 AUROC; perhaps 0.64–0.68 | CPU: est. 20–40 min/epoch (not timed); GPU T4: est. 1–3 min/epoch | Small gain at best; text is the weakest modality |
| Pretrained hate-speech model (e.g. a tweet-trained classifier), zero-shot or fine-tuned | catches explicit slurs; **likely raises identity-word FPs**; label mismatch | 0.5 GB download | Useful as an **explanation flag**, not as the decision |
| Add external text hate corpora to training | different task and domain; shortcut risk | downloads + label audit | Only if a text-only *product* feature is wanted |

**Loss and training for a text baseline:** BCE with `pos_weight` ≈ 5481/3019 ≈ 1.8, or unweighted BCE plus the threshold chosen on val (the current protocol, which already handles imbalance). Max length 64 tokens covers memes. Lower-case only if the encoder is uncased. Keep raw punctuation and emojis. Use 3 seeds, early stopping on val AUROC and label smoothing 0.1.

**Recommendation:** build one text-only baseline (a CLIP-text MLP, or DeBERTa-v3-base on a GPU) to *measure* the text ceiling and power the text-only route in the backend. Don't expect it to approach 74%. Its honest role is the "text-only" row of the ablation table and a fallback when no image is given.

## 8. Image detection: options and recommendation

| Option | Suits this project? | Expected effect | Cost |
|---|---|---|---|
| Frozen CLIP L/14 + linear probe (current) | yes | 0.703 AUROC | done |
| **CLIP ViT-L/14@336 px features** (same family, higher resolution) | **yes**: reads small caption text better, same 768-d space, so ALIGN code is reused | unknown, plausibly +0.01–0.03 AUROC for ALIGN; not guaranteed | about 0.9 GB download; CPU re-extraction est. 2.25× the 224-px cost ≈ 10–12 h for all splits; GPU ≈ 15–30 min |
| Fine-tune the CLIP vision tower (full) | risky | Hate-CLIPper reports unfreezing CLIP **hurts** (below 0.63 AUROC); 8.5k memes is too few for 304M params | not feasible on CPU (est. 9–10 h per image-tower epoch); T4 est. 5–10 min/epoch |
| Fine-tune only the last 2–4 CLIP blocks, or LoRA | possible | uncertain, perhaps 0 to +2 points; overfitting risk medium–high | GPU only |
| ImageNet classifier (ResNet-50, ConvNeXt, EfficientNet) | **poor fit**: trained to recognise objects, can't read text, has no notion of hate symbols or group identity | likely **below** CLIP (literature image-only baselines ≈ 0.52–0.55 AUROC) | GPU recommended |
| VLM (Qwen2-VL-2B with LoRA, already prepped) | **yes**: reads text in the image, reasons about image and text jointly at higher resolution | the only option here with a published track record above frozen CLIP (the VLM plan cites a published Qwen2-VL-2B LoRA result of 0.840 AUROC / 76.2%, on the paper's split and not ours; expect a smaller gain here) | Kaggle T4, est. 1 h/epoch/seed, 6–9 GPU-h total (from the VLM plan) |

**Why not "a dedicated image classifier":** the hate in a meme is rarely a forbidden object. It is a person or group *combined with* a message. Object classifiers have no way to represent that, while CLIP and VLMs were trained on image–text pairs and do.

**Image preprocessing note:** pad-to-square (letterbox) instead of centre-crop would keep the whole caption in view. That needs re-extraction, so it is best combined with the 336-px option rather than done twice.

**Recommendation:** for a pure image-only baseline, use the frozen CLIP image probe or MLP that already exists. For real image-side improvement, put the effort into the VLM (or 336-px CLIP features), because both read more of the image, including its text.

## 9. Approaches A, B and C compared

| | **A: improve ALIGN** | **B: independent text + image, then combine** | **C: improve ALIGN + separate unimodal models** |
|---|---|---|---|
| Expected accuracy (val614, vs 74.1%) | Head tweaks: ±0 (E1–E3 proved). New features (336 px): perhaps +0–2. VLM: perhaps +2–6, **not guaranteed** | **Likely −5 to −10** (concat proxy 66.5%) | Same as A for the decision; unimodal models add coverage and explanations |
| Training time | head: minutes on CPU; 336 px: ~10–12 h CPU extraction or <1 h GPU; VLM: 6–9 GPU-h | text FT and image FT: GPU hours each | A + ~1–2 h for baselines |
| Hardware | CPU for heads; GPU for VLM/fine-tuning | GPU for fine-tuning | Both |
| Dataset needs | existing HM | existing HM is ill-suited; really needs external unimodal datasets | existing HM; external only if a text-only product feature is wanted |
| Complexity | low (A-head) to medium (VLM) | medium–high (two pipelines + fusion + dataset work) | medium |
| Backend compatibility | ALIGN slot unchanged; VLM slot already reserved in `registry.FUTURE_SLOTS` | needs new routes + fusion logic | fits: the "text_only" slot exists in `registry.py` and is marked unavailable |
| Overfitting risk | low (heads), medium (VLM LoRA) | high (two fine-tunes on 8.5k pair-labelled memes) | medium |
| Explaining in a viva | clear: "the meaning is in the combination, so we fuse early" | appealing but **contradicted by our own ablation** | clearest: ablation table (text, image, fusion) + improved fusion |

**Recommended: Approach C, with A as the main line.**
- The decision model stays multimodal (ALIGN now, and the VLM if it beats ALIGN on val).
- Text-only and image-only models are built, measured on the same val614, and used for (a) the ablation table, (b) backend fallback for text-only or missing-image input, and (c) explanation evidence.
- B as the primary design is not recommended, because the evidence says it would lose about 8 points.

## 10. Future fusion: what suits CHEM

| Method | Fit | Why |
|---|---|---|
| Late fusion (OR/AND/max) | **No** | OR inflates identity-word false positives; AND misses combination-only hate |
| Weighted probability average (weights tuned on val) | Weak | Can't recover cross-modal meaning; tuning weights on 614 memes overfits val |
| **Feature-level fusion (ALIGN product, or VLM joint encoding)** | **Yes, primary** | This is where the +0.09 AUROC over the best single modality comes from |
| Trained fusion classifier / stacking (logistic regression on [p_ALIGN, p_text, p_image, p_VLM]) | **Yes, secondary** | Fit on **out-of-fold train predictions**, confirm once on val; small (3–4 weights), so low overfitting risk; explainable as "how much each model is trusted" |

So: keep feature-level fusion as the core. If several models exist later, add a small stacking layer trained on out-of-fold predictions.

## 11. Hardware and time

Measured on this laptop (earlier reports):
- CLIP L/14 image encoding: 1.72 s/meme (extraction) and 1.35 s forward.
- ALIGN head training: minutes per seed.
- E3 total: 30.6 min.

| Task | Laptop CPU | Kaggle T4 ×2 (free, ~30 GPU-h/week, 12 h/session) | Colab free T4 |
|---|---|---|---|
| Heads on cached features (text MLP, image MLP, stacking) | **minutes**, fine locally | unnecessary | unnecessary |
| DeBERTa/RoBERTa-base text fine-tune, 8.5k × 64 tokens, 3 seeds × 5 epochs | est. 5–10 h (20–40 min/epoch, untimed) | est. 15–45 min total | similar to Kaggle, less predictable sessions |
| CLIP L/14@336 feature extraction, all splits (~12.5k images) | est. 10–12 h, resumable script pattern exists | est. 15–30 min | similar |
| CLIP vision partial fine-tune / LoRA | not practical | est. 5–10 min/epoch; 3 seeds × 10 epochs ≈ 3–5 h | possible, session limits bite |
| Qwen2-VL-2B LoRA (already prepped) | impossible | ~1 h/epoch/seed; **6–9 GPU-h** total (VLM plan) | possible but risky |

All GPU figures except the VLM's are **estimates to be confirmed by a short timed smoke run**, which I'd do first in any GPU session.

**Recommendation:** use local CPU for anything on cached features, and Kaggle T4 for any fine-tuning or re-extraction. Colab is the fallback if the Kaggle quota runs out.

## 12. Evaluation strategy

- **Same split for every model:** val614 as the primary validation set, and dev_seen500 as the secondary (balanced) one using the val614 threshold. The 26 no-image val memes are reported separately for text-only fallbacks.
- **Metrics, every model, always both at the val-chosen threshold and at 0.50:** accuracy, precision, recall, F1, AUROC, confusion matrix [[TN, FP], [FN, TP]], plus 95% bootstrap CIs. `chem_eval/protocol.report_validation` already does all of this and appends to `CHEM_results_log.md`.
- **Comparison with ALIGN (74.1% / F1 0.658 / AUROC 0.799):** paired on the same memes, using accuracy difference with bootstrap CI, AUROC difference with CI, and McNemar. **Claim a gain only if the CI excludes 0** (in practice ≳ 3 accuracy points or ≳ 0.015 AUROC).
- **Slices, every model:**
  - FP rate on safe memes with vs without identity words;
  - FN rate on short texts (0–7 words);
  - ECE / Brier for calibration.
- **Never** use training accuracy or train-CV alone as evidence. Train-CV is for choosing configs before val, nothing more.
- **Unimodal models are compared to their own unimodal baselines** (text 0.636, image 0.703) and to ALIGN, so the ablation story is honest.
- **Test sets:** once, at the very end, per final model, through `report_final_test` (it keeps a ledger and refuses repeats). Report test_unseen coverage (1,593/2,000 with images), plus an optional "full 2,000" figure using the text-only fallback, decided before testing.

## 13. Estimated effort

| Step | Implementation | Compute |
|---|---|---|
| R1. Unimodal baselines on cached features (text MLP, image MLP), protocol-v1 eval | ~1–2 h | ~10–20 min CPU |
| R2. Backend text-only route (new model slot; ALIGN and Video GAT untouched) | ~2–3 h | none |
| R3. VLM smoke test then 3-seed training (already prepped) | ~1–2 h of your time on Kaggle | 6–9 GPU-h |
| R4. Optional: CLIP L/14@336 + letterbox features → ALIGN-336 | ~2 h | 10–12 h CPU or <1 h GPU |
| R5. Optional: DeBERTa text fine-tune (if a stronger text-only route is wanted) | ~2 h | <1 h GPU |
| R6. Stacking fusion on OOF predictions | ~2 h | minutes CPU |
| R7. Final one-time test of the frozen best model(s) | ~1 h | minutes |

## 14. Roadmap (each step waits for your approval)

1. **R1 – Unimodal baselines (CPU, no download).** Train a text-only MLP on CLIP text features and an image-only MLP on CLIP image features. Use 3 seeds, protocol v1, and new checkpoints in `model/checkpoints/r1_unimodal/`. This gives the honest text and image numbers and the "combine independent models" comparison with real OR/AND/average results.
2. **Decide on new information** (your call): the VLM on Kaggle (R3, the strongest expected gain) and/or 336-px CLIP features (R4, cheaper and fits the existing code).
3. **R3 / R4 run** with new folders only. Compare against ALIGN using the paired tests in §12.
4. **R2 – Text-only backend route,** using the R1 (or R5) text model, labelled clearly as "text-only, validated at X% on val614". It goes in a new slot; the ALIGN route stays as it is.
5. **R6 – Optional stacking** if two or more strong models exist.
6. **Freeze** the best model by val only, then **R7: one test run** of test_unseen and test_seen, reported with CIs and coverage.
7. **Thesis:** ablation table (text / image / concat / ALIGN / VLM / stack), identity-word slice, calibration, and the honest ceiling (published SOTA ≈ 73–78% accuracy; human ≈ 85%).

**Honest expectation:** R1 will show text and image below ALIGN, which is the expected and explainable result. Any real accuracy gain is most likely to come from R3 (VLM) and maybe R4. Neither is guaranteed, and both are judged only on val until the single final test.
