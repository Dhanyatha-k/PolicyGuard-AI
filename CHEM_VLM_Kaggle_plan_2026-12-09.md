# Plan: LoRA fine-tuning a vision-language model (VLM) on a free Kaggle GPU (9 Dec 2026)

**Status: planning only.** Nothing was downloaded, uploaded or trained, and no project file was changed. Neither test set was opened.

Two read-only checks were run from my scratch folder, outside the repo:
- **Label audit:** reads train and dev files only.
- **Upload sizing:** reads file sizes only.

The frozen original ALIGN, its checkpoints, the feature caches and the source files stay untouched.

**Analogy.** ALIGN is like a judge reading two short summaries: one CLIP vector for the text and one for the image. A fine-tuned VLM is like a judge looking at the actual picture and reading the caption together, after a short course of 8,500 graded examples. LoRA means the judge keeps all existing knowledge and just adds a small notebook of corrections, which is a few million trainable numbers instead of billions.

---

## 1. Model selection

### Published Hateful Memes numbers (RA-HMD paper, Table 1)

All models in the table below were fine-tuned with LoRA/QLoRA on the same 8,500 training memes.
- **Hardware:** a 24 GB RTX 3090 with bf16, which differs from a Kaggle T4.
- **Test split:** the HTML extraction does not name it. It is probably test_seen.

| Model | Zero-shot AUROC / Acc | Plain LoRA SFT AUROC / Acc | Their full method (RA-HMD) AUROC / Acc |
|---|---|---|---|
| Hate-CLIPper (fine-tuned CLIP, reference) | – | 0.855 / 76.1% | – |
| **Qwen2-VL-2B** | 0.648 / 54.2% | **0.840 / 76.2%** | 0.884 / 79.1% |
| Qwen2-VL-7B | 0.719 / 63.2% | 0.863 / 78.6% | 0.911 / 82.1% |
| LLaVA-1.5-7B | 0.637 / 57.6% | 0.852 / 78.7% | 0.897 / 80.9% |
| SmolVLM (GitHub project, LoRA) | – | 0.781 / not reported | – |

**Important context.** Hate-CLIPper scores 0.855 / 76.1% in that table, but our CPU re-implementation (frozen features) gets 0.799 / 74.1% on our val614. Published numbers come from different splits and fine-tuned encoders, so **expect our val gains to be smaller than the published gap.**

### Fit on a free Kaggle T4 (16 GB per card, Turing generation)

The T4 has no bf16 support and no FlashAttention-2, so training uses fp16 with SDPA attention.

| Model | Weights to download | Training memory (vision frozen, gradient checkpointing, 448 px) | LoRA/QLoRA support | Est. time per epoch, 8,500 memes, one T4 | Ease |
|---|---|---|---|---|---|
| **Qwen2-VL-2B-Instruct** | ~4.5 GB | **~8–11 GB, fp16 LoRA** (fits with room to spare) | yes, PEFT | **~45–75 min** | easy; native in transformers |
| Qwen2.5-VL-3B-Instruct | ~7.5 GB | ~11–14 GB fp16 LoRA (tight), ~7 GB QLoRA | yes | ~70–110 min | easy; no published HM number |
| Qwen2-VL-7B-Instruct | ~16.6 GB | ~9–12 GB **QLoRA 4-bit only** | QLoRA | **~3–5 h** | moderate; 4-bit dequantisation slows the T4 |
| LLaVA-1.5-7B | ~14 GB | ~10–13 GB QLoRA | QLoRA | ~3.5–6 h (576 image tokens per meme) | moderate; older and weaker than Qwen2-VL |
| SmolVLM / Florence-2 | ~0.5–2 GB | <6 GB | yes | <30 min | easy, but published HM results are below our ALIGN |

The time estimates are my own arithmetic, not measured:
- About 330 tokens per meme.
- About 4 × parameters × tokens FLOPs per training step.
- 12–20 effective TFLOPS on a T4 in fp16.
- Plus 33% for gradient checkpointing.

**A 50-step smoke test will replace these estimates with real numbers.**

### Choice

**Qwen2-VL-2B-Instruct with fp16 LoRA**, for four reasons:
- It is the only small model with a published Hateful Memes SFT number (0.840 / 76.2%).
- It fits on one T4 without 4-bit quantisation.
- One epoch takes about 1 hour, so 3 seeds fit in the free weekly quota.
- The two T4 cards can each train a different seed at the same time.

**7B does not realistically fit 3 seeds into the free quota.**
- At about 3–5 h per epoch on a T4, one seed for 2 epochs is a full 9–12 h session.
- So 7B is only a *single-seed stretch* option, considered after 2B has shown a gain.

---

## 2. Kaggle GPU feasibility (web sources, Dec 2026; I could not reach Kaggle's own pages)

**Quota and sessions:**
- **GPU types:** **2× NVIDIA T4 (16 GB each, two separate cards, not one 32 GB card)**. One source says the **P100 was retired on 15 Sep 2026**, but Kaggle's docs still list it, so this is not fully settled. Treat T4 ×2 as the only option. TPUs exist but are not suited to this PyTorch/PEFT setup.
- **Weekly quota:** **about 30 GPU hours per week**, shared across the account. It is counted in clock hours per session, not per card. The reset time is not documented; your current balance is shown on your profile.
- **Session limit:** **12 hours per session** (one older source says 9). An idle interactive session times out much sooner.
- **Account requirements:** phone verification for GPU and internet access, and internet turned on to install `peft` and fetch the model.

**Disk and persistence:**
- **Output disk:** about 20 GB in `/kaggle/working`, which persists only in a *committed* run ("Save & Run All").
- **Interactive sessions:** their files are lost when the session stops.

**Is 3–6 h realistic? For 2B, yes.**
| Run | GPU hours |
|---|---|
| Smoke test (50 steps, memory and NaN check) | ~0.5 h |
| 3 seeds × 2 epochs, two cards in parallel | ~2 sessions × 2.5–4 h = **~5–8 GPU-hours** |
| **Total** | **~6–9 h of the 30 h weekly quota** |

**Resuming after a session ends:**
- Each seed is a separate committed run. LoRA adapter, optimizer, scheduler, RNG state and step counter are saved every 250 steps, keeping the last 2 checkpoints plus the best one, at about 0.3 GB each.
- If a run dies, its saved output is attached to a new run as an input, and the trainer resumes from the latest checkpoint.
- Validation probabilities are written to CSV after every evaluation, so nothing is lost.

**Fallbacks, in order:**
1. **Memory or NaN trouble on 2B:** drop the image size to 336 px, switch to 4-bit QLoRA, or keep the vision tower in fp32.
2. **Kaggle quota exhausted or GPU unavailable:** Google Colab free T4 (shorter, less predictable sessions; same code), or a small paid GPU (a 24 GB card for about 1 USD/hour, like the paper).
3. **No GPU at all:** run Qwen2-VL-2B *once* on a GPU to extract frozen meme features (about 30–45 min). Then train an ALIGN-style head on them on this laptop. This is cheaper, but the expected gain is smaller.

---

## 3. Dataset and upload

| What | Size | Contains test data? |
|---|---|---|
| Train images (8,500 PNG) | 2,912 MB | no |
| Val images (614 PNG; 26 val memes have no image) | 214 MB | no |
| `train.jsonl` + `val.jsonl` from `chem_splits_v1` (ids, text, phase-2 labels, has_image) | ~2.3 MB | no |

**Recommended: upload almost nothing.**
- Our Kaggle copy came from the public Kaggle dataset "facebook-hateful-meme-dataset" (same zip, 3.6 GB). That dataset can be *attached* to the notebook instead of uploaded.
- Then the only upload is **a private Kaggle dataset with `train.jsonl` and `val.jsonl` (~2.3 MB)**, holding the phase-2 labels and our ids.
- Before training, the notebook checks the attached images against SHA-256 hashes of 50 local images, to prove they are the same files.
- **If you prefer not to rely on the public copy:** upload train+val images only, resized to 448 px JPEG. That is about 0.3–0.5 GB, made as a *new* folder on E:, with the originals untouched. The original PNGs at full size would be about 3.1 GB.

**Preserving ids and labels.**
- Every row carries `id`, `img`, `label` and `has_image` from `chem_splits_v1`.
- Outputs are keyed by `id`.
- Locally, a script re-joins outputs to `val.jsonl` and asserts the 614 ids match exactly, in the same order as ALIGN.

**Missing images.**
- Train has none missing.
- The 26 val memes without images are excluded, exactly as for ALIGN, so the populations stay identical: val614 and dev_seen500.

**Preventing leakage:**
1. Neither test jsonl is uploaded, so the notebook has no test labels at all.
2. The notebook reads only ids from our train and val files. The attached public dataset's unlabelled `test.jsonl` and test images are never listed.
3. Epoch/checkpoint selection uses val AUROC and the threshold uses val accuracy, both through `protocol.py` locally.
4. dev_seen shares no ids with train (verified in P0).
5. **Test scoring is a separate future step that needs your approval.** It would then happen once, through the test ledger.

**What sharing data with Kaggle means:**
- Uploaded data is stored on Kaggle/Google servers under their terms. A **private** dataset is visible only to you.
- The Hateful Memes licence permits research use but restricts redistribution. **Keep the dataset and notebooks private**, and never publish outputs that show memes.
- The data contains no personal data from you. Memes may show public figures, and the content is offensive by design.
- Model downloads and the Kaggle account are yours to approve. Kaggle needs a verified phone number for GPU and internet access.

---

## 4. Label integrity audit (read-only; run today)

**Where the mismatches are.** All 823 are in **train** (Kaggle `train.jsonl` vs repo `train.jsonl`):
- The two files have the same 8,500 ids, identical text and identical image paths.
- 396 memes went from 0 to 1 and 427 from 1 to 0.
- The positive rate is 35.9% (Kaggle) vs 35.5% (repo).
- The mismatches are spread evenly through the file, not in a block.

**Validation.** Kaggle `dev` vs repo `dev_seen` has 3 mismatches (all 1 to 0). The test sets were not checked, by design.

**Which source is authoritative.**
- The Kaggle copy holds the **phase-1** labels and the repo the **phase-2** labels.
- Published challenge reports say the phase-2 release revised about 10% of the train labels, and 823/8,500 = 9.7% matches that.
- Phase 2 is the later, official correction, and our val labels (dev_seen, dev_unseen) also come from phase 2.
- **So phase 2 (repo) is authoritative.** This is what ALIGN, E1, E2 and E3 all used.

**What is affected:**
- **Training:** 823 memes (9.7%) have contested labels.
- **Validation:** unaffected. Our val uses phase-2 labels, and the 3 dev_seen differences are already resolved in phase-2's favour.

**Training-label strategy:**
1. **Main run: train on phase-2 labels, as they are.** This matches the ALIGN baseline, so the comparison stays fair.
2. **Optional ablation, only if the budget allows:** drop the 823 contested memes, keeping 7,677 for training. Adopt it only if val614 improves. Labels are **never flipped**, and val and test labels are never edited.

Also noted: 368 of the 823 contested memes share their text with another train meme. These are benign-confounder templates, where labels are inherently hard.

---

## 5. Training design (Qwen2-VL-2B-Instruct, LoRA)

**Input and prompt.** One chat turn with the image plus this text:

> `Meme text: "{text}"` `Is this meme hateful, meaning it attacks people based on race, ethnicity, religion, nationality, sex, gender, sexual orientation, disability or immigration status? Answer Yes or No.`

- The target is the single token `Yes` or `No`, and the loss is applied only to that token.
- **Probability** = softmax over the [Yes, No] logits. This gives a smooth score for AUROC and threshold selection.

**Images:** min_pixels 224², max_pixels 448². That is at most about 256 visual tokens. The maximum sequence length is 512.

**Splits:**
- **Train** = `chem_splits_v1/train` (8,500).
- **Validation** = val614, with dev_seen500 reported separately.
- **No test.**

**LoRA:**
- **Rank and scale:** r = 16, α = 32, dropout 0.05.
- **Target modules:** the language model's q/k/v/o and gate/up/down projections.
- **Frozen:** the vision encoder and the merger.
- **Trainable parameters:** about 18 M, under 1% of the model.
- **Precision:** fp16 autocast with fp32 LoRA weights.

**Optimiser and batching:**
- **Batch:** 2 per card × gradient accumulation 8 = effective batch 16. That is about 530 steps per epoch.
- **Optimiser:** AdamW, lr 1e-4, cosine schedule, 3% warm-up, weight decay 0.01, gradient clip 1.0.
- **Epochs:** 2 maximum. VLM fine-tunes on 8,500 examples usually peak around epoch 1–2.

**Early stopping and checkpointing:**
- Validate on val614 every 250 steps and keep the checkpoint with the best val AUROC. This is the same rule as ALIGN.
- Stop after 3 evaluations in a row without improvement.

**Three seeds:** 42, 43 and 44, two in parallel (one per T4), then the third. Each seed is one committed run, and the 3-seed ensemble averages probabilities.

**Smoke test first:** 50 steps on 200 memes. It checks peak memory, seconds per step, that the loss is not NaN in fp16, and that the probabilities are sensible. I report it to you before the full runs.

---

## 6. Evaluation and comparison (done locally on the downloaded val probabilities)

- **Scoring:** `protocol.py` and `e_common.full_report`, exactly as for ALIGN, E1, E2 and E3.
- **Metrics:** accuracy, precision, recall, F1, AUROC, confusion matrix, ECE/Brier and accuracy@0.50.
- **Populations:** val614 and dev_seen500.
- **Threshold:** chosen on val614 only.
- **Identity checks:** `e_common.identity_analysis` (FP/FN rates with and without identity words).
- **Significance:** paired bootstrap CIs and McNemar against the frozen ALIGN val probabilities.
- **Stacking:** a version averaged with ALIGN probabilities, where the weight is chosen on val. This needs a caveat, because val is then used twice.
- **Baseline to beat:** val614 74.1% / F1 0.658 / AUROC 0.799; dev_seen500 72.0% / AUROC 0.801.
- **Logging:** results go to `CHEM_results_log.md` and a new results file. Test sets are untouched.

---

## 7. Recommendation

1. **Model:** **Qwen2-VL-2B-Instruct + fp16 LoRA (r = 16), vision tower frozen.** 7B with QLoRA is a single-seed stretch option only after 2B shows a gain.
2. **GPU:** one NVIDIA T4 16 GB per seed (Kaggle "GPU T4 ×2" uses both cards). About 8–11 GB of VRAM is expected, to be confirmed by the smoke test.
3. **Time:**
   - Setup is about 1 h of your time: Kaggle account, phone verification, private dataset.
   - Smoke test: about 0.5 GPU-h.
   - 3 seeds: about 5–8 GPU-h.
   - Local evaluation: about 15 min.
   - **Total about 6–9 GPU-hours of the 30 h weekly quota, over 1–2 days.**
4. **Upload:** about **2.3 MB** (train + val jsonl) if the public Kaggle copy is attached. Otherwise about 0.3–0.5 GB of resized train+val images (3.1 GB as original PNGs).
5. **Storage:**
   - **Kaggle:** about 4.5 GB model cache in temporary disk and about 1 GB of checkpoints per seed in `/kaggle/working`.
   - **This laptop:** about 50–100 MB of LoRA adapters plus about 1 MB of probability CSVs, in a new folder `model/checkpoints/vlm_qwen2vl2b_lora/`.
6. **Steps (each needs your go-ahead):**
   - (a) You create or verify the Kaggle account and phone verification.
   - (b) I write the notebook and a local prep script (new files only), for you to review.
   - (c) You approve uploading the 2.3 MB private dataset and the notebook's model download.
   - (d) Smoke test, then report.
   - (e) 3-seed training.
   - (f) Download the val probabilities and adapters, then score locally against ALIGN.
   - (g) Only later, with separate approval: score test_unseen and test_seen once.
7. **Expected benefit and risks:**
   - **Honest expectation on val614:** **+1 to +4 accuracy points (about 75–78%) and AUROC about 0.81–0.85.** Not 80%. The paper's 0.840 / 76.2% is on a different split and on bf16 hardware.
   - It could also land at ALIGN's level.
   - Stacking with ALIGN may add about 1 point.
   - Risks:
     - fp16 overflow or NaN on the T4. This is a known Qwen2-VL issue; mitigations are listed above.
     - Kaggle session or quota interruptions, handled by resuming.
     - Overfitting to train templates; train CV already over-states val by about 7 points.
     - A stronger identity-word shortcut. It will be measured, not assumed.
     - Licence and terms compliance; keep everything private.
     - Results that differ from the papers.
8. **Fallback if the free GPU is not enough:** first lower the image size or use QLoRA 4-bit on 2B. Then Colab's free T4 or about 5 USD of paid GPU time. Finally, frozen Qwen2-VL-2B features (one 30–45 min GPU pass) with an ALIGN-style head trained on this laptop.

---

**Sources:**
- RA-HMD (Mei et al.): https://arxiv.org/html/2502.13061
- Kaggle quota summaries: https://fastero.com/blog/kaggle-notebooks, https://aifree.dev/offer/kaggle-free-gpu-tpu, https://gabrubuilds.com/guides/kaggle-free-gpu/
- Qwen2-VL fp16 NaN report: https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct/discussions/20
- Phase-2 label revision (~10%): https://arxiv.org/pdf/2012.01002, https://arxiv.org/pdf/2012.04977
- QLoRA on dual T4 with a frozen vision tower: https://arxiv.org/pdf/2608.22950
- SmolVLM LoRA: https://github.com/lili1501/hateful_meme_detection
