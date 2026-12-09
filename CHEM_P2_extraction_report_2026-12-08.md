# P2 feature extraction report (CLIP ViT-L/14), 8 Dec 2026

- **Script:** `chem_eval/extract_features_clipL14_resumable.py`, one uninterrupted run from 16:16:47 to 20:53:21 (4.6 h). 13 chunks, no errors.
- **Model:** openai CLIP ViT-L/14. The weights sha256 starts `b8cca3fd41ae…` (clip 1.0, torch 2.13.0+cpu), and the full record is in `progress.json`.
- **Output:** `E:\policy-guard-data\clip_l14_features_v1\` holds the final files train/val/test_unseen/test_seen `.pt`, plus `_chunks\`, `progress.json` and `missing_images.json`.

| Split | Rows | With image | Skipped (no image) | Feature shape |
|---|---:|---:|---:|---|
| train | 8,500 | 8,500 | 0 | 8500×768 text + image |
| val | 640 | 614 | 26 | 640×768 |
| test_unseen | 2,000 | 1,593 | 407 | 2000×768 |
| test_seen | 1,000 | 1,000 | 0 | 1000×768 |
| **Total** | **12,140** | **11,707** | **433** | |

**Checks:**
- Row order and labels match the protocol split files exactly.
- No NaN values anywhere.
- All 433 skipped memes have all-zero image features and `has_image=False`, and they are listed in `missing_images.json`. They must be excluded from any text+image training or evaluation.
- Id overlap between train and val, train and test_unseen, and train and test_seen is **0**. Overlap between val and either test set, and between the two test sets, is also 0.

No training was run. The test sets were not used.
