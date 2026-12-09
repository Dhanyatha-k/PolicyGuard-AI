# Qwen2-VL-2B LoRA on Kaggle: files, checks and click-by-click steps (9 Dec 2026)

Approved scope: one day, free GPU only, test sets untouched. **Nothing has been uploaded or run on Kaggle yet.**

## 1. New files (all in `chem_vlm/`; nothing existing was changed)

| File | Runs where | Reads | Writes |
|---|---|---|---|
| `prep_kaggle_upload.py` | laptop | `chem_splits_v1/train.jsonl` and `val.jsonl`, local images, file names in the Kaggle image folder. **Never test.** | Dry run (default): nothing. With `--write`: a NEW folder `E:\policy-guard-data\vlm_kaggle_upload_v1\`; refuses if it already exists |
| `vlm_train.py` | Kaggle | the private dataset and public images | only `/kaggle/working/…` on Kaggle |
| `build_notebook.py` | laptop | `vlm_train.py` | `chem_vlm_qwen2vl2b_lora.ipynb` (new; refuses to overwrite) |
| `chem_vlm_qwen2vl2b_lora.ipynb` | Kaggle | – | the notebook you import into Kaggle |
| `chem_vlm_qwen2vl2b_lora_draft_superseded.ipynb` | – | – | my first build, kept and not used. A later fix made the extra-image search work however Kaggle unzips the upload. |
| `score_vlm_val.py` | laptop | the downloaded `val_probs_best.csv` files, `val.jsonl`, frozen ALIGN val probabilities (read-only) | NEW folder `model/checkpoints/vlm_qwen2vl2b_lora/`, plus rows appended to `CHEM_results_log.md` |

### Checks already done (read-only or in scratch)

**Prep script dry run:**
- 8,500 train rows (5,481 safe / 3,019 harmful).
- 614 val rows, of which 500 are dev_seen. The 26 val memes without images are excluded.
- **60/60 sampled images are byte-identical** between our local copy and the Kaggle image copy.
- **Finding: 114 val images are not in the public Kaggle copy.** They are the dev_unseen-only memes, all safe (34 MB). Without them, the validation population would differ from ALIGN's 614. **So the private upload must include them, along with a small hash file.** That is a bit more than the train.jsonl + val.jsonl you expected.

**Scoring script:**
- Dry-run in my scratch folder on *fake* inputs (copies of ALIGN's own probabilities).
- It reproduces ALIGN's 74.10% / 0.799 exactly, so the id order and metrics are wired correctly.
- No log rows or repo files were written.

**Training script:**
- Syntax-checked only.
- It **cannot be tested on this laptop.** The local transformers 4.39 predates Qwen2-VL (4.45+), and there is no GPU.
- The Kaggle smoke test is its first real run.

### How the model works (`vlm_train.py`)

**Inputs:**
- The meme image is resized to between 224² and 448² pixels, which gives at most about 256 image tokens.
- The prompt is: `Meme text: "<text>". Is this meme hateful, meaning it attacks people based on race, …? Answer Yes or No.`

**Model:**
- Qwen2-VL-2B in fp16. The vision tower is frozen.
- LoRA r = 16 / α = 32 on the language model's q/k/v/o/gate/up/down projections, about 18 M trainable parameters.

**Two outputs from the last prompt position:**
1. **Classifier head** (dropout 0.1 + linear): gives **p_head, the reported probability**.
2. **Next-token "Yes"/"No" logits:** give p_yesno, a diagnostic only.

**Loss:** BCE(head) + 1.0 × cross-entropy of the next token (Yes if harmful, No if not).

**Training settings:**
- Batch: 2 per step × 8 accumulation = 16, about 532 steps per epoch.
- Optimiser: AdamW. Learning rate 1e-4 for LoRA and 1e-3 for the head, cosine schedule with 3% warm-up, weight decay 0.01, gradient clip 1.0.
- Epochs: 2 at most.
- Precision: fp16 autocast with GradScaler. LoRA weights are kept in fp32.

**Validation, stopping and checkpoints:**
- **Validation:** all 614 val memes every 250 steps. The best val614 AUROC of p_head picks the checkpoint, and early stopping kicks in after 3 evaluations with no gain.
- **Resume checkpoints:** every 250 steps, including optimiser, scaler and RNG state. They are written atomically and the newest 2 are kept. A dead session resumes from the latest one.

**Smoke mode:**
- 50 optimiser steps on 200 train memes, then a 64-meme validation timing run and a save/reload test.
- It writes `smoke_report.json`: peak memory, s/step, non-finite losses, fp16 overflow skips, loss at the start and end, and projected time per epoch.
- **It exits with STOP if the loss went NaN or one epoch would take more than 2 h.**

## 2. Your steps (Kaggle's labels may differ slightly)

**A. Build the upload folder.** Needs your OK; it only creates a new local folder.

```powershell
.\.venv\Scripts\python.exe chem_vlm\prep_kaggle_upload.py --write
```

This creates `E:\policy-guard-data\vlm_kaggle_upload_v1\`, about 37 MB:
- `train.jsonl`, about 2 MB
- `val.jsonl`
- `image_sha256_check.json`
- `manifest.json`
- `extra_val_img\` with 114 PNGs

**B. Kaggle account.**
1. Sign in at kaggle.com.
2. Click your profile picture, then **Settings**.
3. Under **Phone verification**, verify your number. This is needed for GPU and internet access.

**C. Private dataset (upload).**
1. Go to kaggle.com, then **Datasets**, then **+ New Dataset**.
2. Drag in the four files from `vlm_kaggle_upload_v1`: `train.jsonl`, `val.jsonl`, `image_sha256_check.json` and `manifest.json`.
3. Add the `extra_val_img` folder. If folders can't be dragged, right-click it in Explorer, choose **Compress to ZIP**, and upload the zip. Kaggle unzips it, and the notebook searches for the images.
4. Name it **chem-vlm-trainval** and set Visibility to **Private**. Click **Create**.
5. Check that the dataset page shows 4 files plus 114 images. **Upload no test files.**

**D. Notebook.**
1. Go to **Code**, then **+ New Notebook**, then **File**, then **Import Notebook**. Upload `chem_vlm\chem_vlm_qwen2vl2b_lora.ipynb`.
2. In the right panel under **Session options**, set **Accelerator** to **GPU T4 x2** and **Internet** to **On**.
3. Click **+ Add Input**. Search **facebook-hateful-meme-dataset** (about 3.6 GB, with train/dev/test jsonl and an `img` folder) and click **Add**. Before training, the notebook checks 60 image hashes against your local copy and stops if any differ.
4. Click **+ Add Input** again. Under **Your Datasets**, choose **chem-vlm-trainval** and click **Add**.

**E. Smoke test (interactive, about 15–25 min including the ~4.5 GB model download).**
1. Leave `MODE = "smoke"` and click **Run All**.
2. Paste me the **SMOKE REPORT** line, or `smoke_report.json`.

The test stops on its own if the loss is NaN or the projected time per epoch is over 2 hours. In either case I'll come back to you before anything else runs.

**F. Training (only after we've checked the smoke report together).**
1. Set `MODE = "train"`.
2. Click **Save Version**, then **Save & Run All (Commit)**. It runs in the background for up to 12 h, and you can close the browser.
3. Seeds 42 and 43 run in parallel, one per T4. Expected time is about 2–4 h, to be confirmed by the smoke test.
4. When it's done, open the version, go to the **Output** tab, and download the `train_seed42` and `train_seed43` folders into `E:\policy-guard-data\vlm_kaggle_outputs_v1\`. You need these files from each: `val_probs_best.csv`, `history.json`, `log.txt` and `best_trainable.pt`.
5. If the session died: create a new version, click **+ Add Input**, then **Notebook Output Files**, and pick your previous version. Set `RESUME_FROM` to that input path, then click **Save & Run All** again.

**G. Scoring (laptop, me).**

```powershell
.\.venv\Scripts\python.exe -m chem_vlm.score_vlm_val --run_dir "E:\policy-guard-data\vlm_kaggle_outputs_v1"
```

This compares against the frozen ALIGN on val614 and dev_seen500. It reports accuracy, precision, recall, F1, AUROC, confusion matrices, accuracy at 0.50, calibration, identity-word FP/FN rates, paired bootstrap CIs and McNemar. **The threshold comes from val614 only.**

## 3. Data-sharing reminder

- The upload holds meme ids, meme texts, labels and 114 meme images, all from the research dataset.
- It holds no personal data of yours and no test data.
- Keep the dataset and notebook **Private**, because the Hateful Memes licence restricts redistribution.
