# Train/val data integrity checks before the Qwen2-VL smoke test (9 Dec 2026)

**What was checked.** The script is `chem_vlm/verify_trainval_integrity.py`, a new file. It is read-only:
- It opens only `train.jsonl`, `val.jsonl`, `manifest.json`, `image_sha256_check.json` and the images those two jsonl files name.
- **It never opens a test file**, loads no model and trains nothing. MODE stays "smoke".

The same code runs in two places:
1. **On the laptop**, on `E:\policy-guard-data\vlm_kaggle_upload_v1` (the folder you uploaded) plus the local Kaggle-copy images. **Done; results below.**
2. **On Kaggle**, as one pasted cell, on your attached datasets. **Pending: you run it.** Its results get added here.

## Laptop results: 19/19 checks pass

| # | Check | Result |
|---|---|---|
| 0a | No test-named file in the private dataset | PASS (118 files) |
| 0b | Every file matches the manifest SHA-256 | PASS (117/117) |
| 1a | Record counts | PASS: train 8,500, val 614 |
| 1b | Every record has exactly id, img_file, text, label, source | PASS |
| 1c | Labels are 0/1 integers | PASS |
| 1d | Label counts match manifest | PASS: train 5,481 safe / 3,019 harmful; val 367 / 247 |
| 1e | Sources | PASS: train all "train"; val 500 dev_seen + 114 dev_unseen |
| 1f | No empty meme text | PASS |
| 1g | No duplicate ids or image files within train / within val | PASS / PASS |
| 1h | No train/val overlap (ids or image files) | PASS |
| 1i | Image file name matches id (8291 → 08291.png) | PASS |
| 1j | The 26 no-image val memes are excluded | PASS |
| 2a | **Missing images:** every record's image resolves | **PASS, 0 missing** (train 8,500 public; val 500 public + 114 extra) |
| 2b | The 114 extra images are all used, only by dev_unseen val memes, and none is also in the public copy | PASS |
| 3a | **Corrupted images:** every image opens, fully decodes and converts to RGB | **PASS, 0 corrupted** (9,114 decoded) |
| info | Byte-identical images under different ids | 0 groups |
| 4a | 60 sampled public images byte-identical to the laptop copy | PASS (60/60) |
| 5a | Training script reads only train.jsonl and val.jsonl, and names no test file or folder | PASS |

**About 3a.** Image modes are 8,995 RGB, 108 RGBA and 11 grayscale. All are converted to RGB by the training script, so they are fine. Sizes range from 37,600 to 678,975 pixels, which the processor resizes to 224²–448².

## Test isolation (item 5 of your request)

- **Private dataset:** contains no test file (check 0a). Its ids are exactly the protocol-v1 train and val ids, and P0 verified that those share **0 ids** with test_seen and test_unseen (`chem_splits_v1/manifest.json`).
- **Public dataset:** it does contain an unlabelled `test.jsonl` and test images. The notebook **never lists or opens them**; it only opens image files named in our train.jsonl and val.jsonl.
- **Training script** (`vlm_train.py`): it reads only `train.jsonl` and `val.jsonl` (check 5a). Checkpoint selection and early stopping use val614 AUROC only.
- **Notebook cells:** the only mention of "test" in code is an assert that **stops** the notebook if a test file appears in the private dataset. The other mentions are comments ("smoke test", "no test data").
- **Threshold:** chosen locally by `score_vlm_val.py` on val614 only. That script never touches test_seen or test_unseen.

## Kaggle run: how to run only this cell

1. In your Kaggle notebook, click **+ Code** to add a new empty cell.
2. Open `chem_vlm\verify_trainval_integrity.py`, copy **all** of it, and paste it into that cell. The script already knows your two dataset paths.
3. Click the ▶ button on **that cell only**, or press Shift+Enter. **Do not click Run All.** It does not import torch or load the model, and takes about 2–5 minutes.
4. Paste me everything from the first `[PASS]`/`[FAIL]` line to the `SUMMARY` line. The cell also saves `/kaggle/working/integrity_report.json`.

The GPU quota counts while the session is on with T4 x2. You can set the Accelerator to None for this check, which restarts the session. If you do, switch back to GPU T4 x2 before the smoke test.

## Kaggle results

*(to be filled in from your pasted output)*
