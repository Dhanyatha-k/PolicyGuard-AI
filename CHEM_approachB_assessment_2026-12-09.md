# Approach B (independent text and image models) vs fusion: assessment, 9 Dec 2026

**Scope:** assessment only. No code was changed, nothing was trained or downloaded, and no test split was read. Every number below comes from earlier reports in this repo (`CHEM_align_diagnostics_2026-12-08.md`, `CHEM_E1_E2_results_2026-12-08.md`, `CHEM_E3_tags_results_2026-12-09.md`), all on validation data. Published figures quoted from memory are marked as such and should be checked against the papers before they go into the thesis.

## 1. The short answer

On Hateful Memes, approach B would very likely be **worse** than the current ALIGN fusion, by roughly 5 to 10 accuracy points on val614. That is not a weakness of our models. The dataset was built so that this happens.

## 2. Analogy first

Think of a meme like a joke made of a setup and a punchline. "Look how many people love you" is harmless. A photo of an empty desert is harmless. Put them together and the result is mocking. Someone who only reads the setup, and a second person who only looks at the photo, each honestly report "nothing wrong here". Asking them separately and then combining their answers cannot recover a meaning that exists only in the combination.

## 3. Why Hateful Memes punishes unimodal models

**Benign confounders.** For many hateful memes, Facebook AI added near-copies to the dataset:
- the **same text** with a different, harmless image, labelled *not hateful*;
- the **same image** with different, harmless text, labelled *not hateful*.

So the identical caption appears with both labels, and so does the identical picture. A text-only model sees the same input with opposite labels, and the best it can do is learn base rates for words. That is exactly where our **identity-word shortcut** comes from: in val614, ALIGN's false-positive rate is 0.50 on safe memes with identity words versus 0.13 without them.

Formally: if the label is y = f(text, image) and the dataset contains pairs where text is fixed but y flips, then no function g(text) alone can be right on both members of the pair. Each confounder pair guarantees at least one error for a text-only model, and the same holds for image-only.

## 4. What our own numbers already say

Logistic probes on the same frozen CLIP ViT-L/14 features, val614 (from the diagnostics report):

| Model | Val AUROC | Acc at val threshold |
|---|---:|---:|
| Text only | 0.636 | 62.4% |
| Image only | 0.703 | 67.1% |
| Concat [text, image], linear | 0.712 | 66.5% |
| **ALIGN (non-linear text×image interaction), 3-seed ensemble** | **0.799** | **74.1%** |

Majority-class accuracy on val614 is 59.8%.

The concat probe is effectively a late fusion of a text model and an image model, and it is the best-case version of approach B, because it is trained jointly on the same labels. It reaches 66.5%, which is 7.6 points below ALIGN. A B design that trains the two models separately and combines their scores afterwards would most likely land at or below that figure.

**Published picture (from memory, verify):** the original Hateful Memes paper (Kiela et al., 2020) reported unimodal text and image baselines in roughly the 52 to 60% accuracy range, simple late fusion no better than text alone, and multimodal pretrained models around 64 to 65%, against human accuracy of about 85%. The best challenge systems and later CLIP-based work (e.g. Hate-CLIPper) reach roughly 73 to 78% accuracy. Our 74.1% on val is already inside that band.

## 5. How B would combine the two answers, and why each rule fails

| Rule | What happens on Hateful Memes |
|---|---|
| **OR** (harmful if either model says so) | Recall rises but false positives explode, because every confounder that reuses hateful text or a hateful-looking image is flagged. The identity-word shortcut gets worse, not better. |
| **AND** (harmful only if both agree) | Very low recall. Most hateful memes are hateful only in combination, so neither model fires. |
| **Average or max of scores** | Equivalent to the concat probe at best: about 0.71 AUROC, about 66% accuracy. |

## 6. Would separate text-only and image-only harmful datasets fix this?

Mostly no, for the benchmark. Partly yes, for the product.

**What they could bring:**
- **Text datasets** of hate speech or offensive language (for example HateXplain or Davidson-style tweet corpora) could teach a text model to recognise explicit slurs and obfuscated spellings. That matters: our confident false negatives include stretched slur spellings.
- **Image datasets** of hate symbols, violent or extremist imagery could teach an image model to spot content that is harmful on its own.

**Why they would not lift Hateful Memes accuracy much:**
- They answer a different question: "is this text harmful by itself?" Hateful Memes asks "is this text *with this image* hateful?" The hard cases, and most of our remaining errors, are the second kind.
- **Label definitions differ.** "Offensive" or "toxic" in tweet datasets is not the same as "hateful" in Hateful Memes, which targets protected characteristics. Mixing them would add noise. Project rule 3 applies: check overlap and label consistency before combining anything.
- **Domain shift.** Tweets and stock photos look nothing like meme text over an image.
- **Shortcut risk.** Text hate corpora are known to over-associate identity words with toxicity, which would reinforce the exact false-positive pattern we are trying to remove.
- **Cost.** New downloads, new licences, new label audits, new evaluation. All before any expected gain on this benchmark.

## 7. Where a B-style component *is* useful

1. **Explainability, not decision.** Separate detectors can produce evidence lines for the explanation layer, such as "text contains a known slur" or "image contains a hate symbol". This fits CHEM's policy-aware explanations. The final label should still come from the fused model.
2. **Missing-image fallback.** 26 val memes and 407 test_unseen memes have no image. The text-only probe gets 22 of the 26 val cases right (all of which are safe). A text-only path is a reasonable fallback for the "full 2,000" figure, reported separately.
3. **Real-world unimodal content.** Outside the benchmark, plain text posts and plain images do occur, and a policy system needs unimodal paths for them. That is a product requirement, separate from the meme accuracy question.

If any of these is pursued, the unimodal signal should go in as an *input to* or *explanation alongside* fusion, evaluated on val614 and dev_seen500 for its effect on false positives, and never as an OR override.

## 8. Recommendation

- **Do not replace fusion with approach B** for the harmful-meme classifier. Expected result is about 66% or lower on val614, against 74.1% for ALIGN.
- **Do not collect separate text-only and image-only datasets to improve Hateful Memes accuracy.** The expected benefit is small and the shortcut risk is real.
- **Keep ALIGN as the frozen baseline.** E1, E2 and E3 showed head-level changes on the same CLIP features no longer move val beyond noise. The only route in the existing plans with a realistic chance at the high 70s is VLM fine-tuning on a GPU (`CHEM_VLM_Kaggle_plan_2026-12-09.md`), which brings genuinely new information.
- **For the thesis:** present the unimodal probes against ALIGN (table in section 4) as evidence that the task needs multimodal reasoning. This is a strength of the write-up, not a weakness.

**Optional check, needs approval:** fit separate text-only and image-only probes and score OR, AND and average combinations on val614, so B can be shown with real numbers instead of the concat proxy. It would take about 5 minutes on CPU with the existing feature caches, writes only a new results file, and touches no test data.
