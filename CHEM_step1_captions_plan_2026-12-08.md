# Step 1 plan: image captions + detected entities (8 Dec 2026). Not started.

Nothing was downloaded, extracted or trained to make this plan. Everything below is an estimate unless it says "measured".

## 1. How it fits the current pipeline

**Current pipeline:**
- `chem_splits_v1` gives the meme ids.
- CLIP ViT-L/14 text and image embeddings come from `clip_l14_features_v1`.
- The ALIGN head produces `p3_hateclipper_align_seed{42,43,44}.pt`.
- Results are scored with the protocol helpers.

**New pieces.** All are new files with the `e3_` prefix and new folders. Nothing existing is edited.
- **a) Entity tags, at zero extraction cost.** Score each meme's *cached* CLIP image embedding against about 60 text prompts. Examples: "a photo of a mosque", "a swastika", "a Ku Klux Klan hood", "a monkey", "a person in a wheelchair", "a woman in a hijab", "a Black man", "a Jewish man", "a gun", "a pig", "a dishwasher".
  - This gives a 60-dimensional tag vector per meme.
  - Only the prompts need encoding, using the CLIP L/14 weights already on disk.
  - The CLIP image cache is only *read*.
- **b) Captions.** A captioning model writes one sentence per image, for example "a man in a turban holding a gun".
  - Captions are saved as text with a resumable chunk layout, the same as P2.
  - Each caption is then encoded with the CLIP L/14 *text* tower, so it lands in the same space as the meme text and image.
- **c) New head, "ALIGN+".** A separate model that keeps the ALIGN product and adds caption and tag features:
  - fused = [ t⊙i , c⊙t , c⊙i , W·tags ]
  - Here t is the meme-text embedding, i the image embedding and c the caption embedding.
  - It is trained from scratch with the same protocol: train set only, checkpoint by val AUROC, threshold by val accuracy, 3 seeds plus an ensemble.
  - **The original ALIGN is only read**: its saved validation probabilities are used as the comparison baseline.

## 2. Lightweight models for this laptop

**Hardware:** i5-8365U, 4 cores / 8 threads, 16 GB RAM, no GPU. C: has 8.6 GB free and E: has 160 GB free. Software: transformers 4.39.3 and torch 2.13.0+cpu.

| Purpose | Recommended | Size | New packages? | Licence | Notes |
|---|---|---|---|---|---|
| Captions | **Salesforce/blip-image-captioning-base** | ~1 GB | none | BSD-3 | Best quality/speed balance that runs in the current environment |
| (heavier alternative) | blip-image-captioning-large | ~1.9 GB | none | BSD-3 | Roughly 2× slower, slightly better captions |
| Entity tags | **CLIP ViT-L/14 zero-shot (already on disk)** | 0 | none | MIT | Image-level "detected entities" from the cached embeddings; no boxes needed for classification |
| Boxes (optional) | google/owlvit-base-patch32 | ~0.6 GB | none | Apache-2.0 | Open-vocabulary detector; only worth it if the tags help |
| Not recommended | Florence-2, DETR, YOLOv8 | – | need timm/einops or ultralytics | YOLO is AGPL | Would need environment changes; COCO classes add little for hate |
| Not feasible on CPU | BLIP-2 / InstructBLIP / LLaVA (Pro-Cap's VQA captions) | 4–15 GB | – | – | Needs a GPU (Colab/Kaggle) |

New downloads would go to a **new Hugging Face cache on E:** (`E:\policy-guard-data\hf_cache_e3`), set only for these runs. This avoids filling C:. The existing C: cache and CLIP weights are not touched.

## 3. Time estimates (this laptop)

| Stage | Estimate | Basis |
|---|---|---|
| Setup: download BLIP-base (~1 GB) | 5–15 min | depends on connection |
| Timing probe: BLIP-base on 20 images | ~2 min | – |
| **(a) Entity tags** for all 12,140 memes | **< 5 min** | only prompts are encoded; the image cache is reused |
| **(b) Captions**, BLIP-base, 11,707 images, greedy decoding | **~4–6.5 h** (to be confirmed by the probe) | ViT-B/16 at 384 px encoder ≈ 0.7× the cost of the ViT-L/14 forward we measured at 1.35 s; the decoder adds ~0.3–0.6 s |
| (b′) Captions with BLIP-large | ~9–12 h | not recommended on this CPU |
| (b) Caption → CLIP L/14 text embeddings | ~10–15 min | the text tower is fast |
| Optional OWL-ViT boxes | ~3–5 h | only if the tags show value |
| **Training ALIGN+**, 3 seeds per variant | **~10–25 min per variant**; plan 3–4 variants, ~1–1.5 h | measured: an ALIGN run takes ~1.7 min |
| Evaluation on val614 + dev_seen500, with calibration, identity analysis and paired tests vs ALIGN | ~2 min | seconds per model |
| **Total** | **≈ 6–9 h**, mostly the overnight caption run | – |

## 4. Storage, CPU and GPU

| Item | Size and location |
|---|---|
| BLIP-base weights | ~1 GB, in the new E: cache |
| Captions (text, chunked) | ~2–3 MB on E: |
| Caption CLIP embeddings | ~40 MB, plus ~40 MB of chunks on E: |
| Tag vectors | ~3 MB on E: |
| New checkpoints | ~30 MB per variant × 3 seeds on C: |
| **Total** | **~1.2 GB on E:, plus < 150 MB on C:** |

- **CPU:** all 4 cores for about 4–6.5 h during captioning, the same load as the P2 run.
- **RAM:** under 3 GB.
- **GPU:** none needed. A GPU would only matter for the BLIP-2/LLaVA route.

## 5. Why it could help, and its limits

**Why it could help.**
- Our biggest error group is harmful memes with neutral text, where the hate is carried by the image. 23.5% of the memes scored below 0.1 are harmful.
- Captions and tags make the image's content explicit in words (people, religious symbols, animals, weapons). CLIP text can then relate those words to the meme text, for example text "the original scarecrow" plus caption "a black man".
- Published work shows captions help on this dataset:
  - PromptHate (Cao et al., 2022): about 72–73% accuracy on test_unseen.
  - Pro-Cap (2023): +1–4 points from richer VQA captions over plain captions.
  - Those systems used heavier models and fine-tuned RoBERTa, which we can't do on this CPU.

**Limits.**
- **Generic captions.** BLIP-base captions are short and generic ("a man in a suit") and rarely name the group or the symbol that makes a meme hateful.
- **Captioning the overlay.** BLIP can also describe the meme's own text overlay instead of the picture.
- **Errors in the tags themselves.** Zero-shot tags for protected attributes (race, religion) are noisy and can encode stereotypes, which could *strengthen* the identity-word shortcut. I will check the identity-word error rates explicitly. **This needs an ethics note in your report.**
- **Reasoning gap.** Many misses need world knowledge or sarcasm. No caption fixes those.
- **Statistical limit.** Validation has only 614 memes, so gains under ~2–3 points cannot be called significant.

**Realistic expected improvement: 0 to +2 accuracy points on validation**, possibly zero. 80% is not realistic with this approach on CPU.

## 6. What stays untouched

- The original ALIGN checkpoints `p3_hateclipper_align_seed*.pt` are **only read**, for their saved validation probabilities. They are not retrained or modified.
- All E1/E2/P1/P2/V4 checkpoints and the `clip_b32_features_v1` and `clip_l14_features_v1` caches are only read or left alone.
- Every script refuses to overwrite and writes only to new `e3_*` paths: `E:\policy-guard-data\e3_captions_v1\`, `E:\policy-guard-data\e3_tags_v1\` and `model\checkpoints\e3_alignplus\`.
- Neither test set is read.

## Proposed order (each step waits for your OK)

1. **Tags only, about 30 min total.** Compute the CLIP tag vectors, then train "ALIGN+tags" with 3 seeds, scored on validation only. This is a cheap test of whether explicit image entities help at all.
2. **BLIP-base download and a 20-image timing probe, about 15 min.** I'll report real captions and the real per-image time.
3. **Overnight caption extraction**, resumable, about 4–6.5 h.
4. **ALIGN+captions and ALIGN+captions+tags**, 3 seeds each. Results on val614 and dev_seen500, with paired tests against the frozen ALIGN.
