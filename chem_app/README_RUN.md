# CHEM web app: how to run

From `C:\Users\HP\OneDrive\Desktop\policy-guard-ai` in PowerShell:

```powershell
.venv\Scripts\python.exe -m uvicorn chem_app.api.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/ (the backend serves the frontend too).

To serve the frontend separately (optional), run this in a second terminal and open http://localhost:5500/. It calls the API on port 8000.

```powershell
.venv\Scripts\python.exe -m http.server 5500 -d chem_app\frontend
```

Smoke test (with the backend running; it uses validation data only):

```powershell
.venv\Scripts\python.exe -m chem_app.tests.smoke_test_api --video <path to any .avi/.mp4>
```

## What is connected

| Input | Model | Files (read-only) | Threshold |
|---|---|---|---|
| Text + image | ALIGN: Hate-CLIPper align head, mean of 3 seeds (`chem_eval/train_hateclipper_p3.py`) | `model/checkpoints/p3_hateclipper_align_seed42/43/44.pt`; its input features come from CLIP ViT-L/14, extracted exactly as in `extract_features_clipL14_resumable.py` | 0.15 (val) |
| Video | Video GAT baseline (`model/gat_model_pre_v7.py` architecture) + the `video_train.py` pipeline | `model/checkpoints/baseline_video_gat.pt` (identical to `best_video_gat.pt`) | 0.23 (val) |
| Audio | none: no trained audio model exists | – | – |
| Text only | none: ALIGN needs an image | – | – |

Verified on 2026-12-09:
* ALIGN on the cached val features gives acc 0.7410, F1 0.6581, AUROC 0.7992 (the recorded 74.1%). Live feature extraction gives the same probabilities as the cache.
* For 2 val sequences, the live Video GAT graphs equal the training cache graphs exactly (max diff 0.0, same edges).

## Final system verdict (chem_app/decision.py)

The dashboard renders one `report` object built by `chem_app/decision.py`. The model outputs inside it are never changed.

* **Text policy rule (capitalization rule, configured by the project owner on 2026-12-09).** Find the first alphabetic character of the submitted text, skipping leading spaces and non-letters. Uppercase gives HARMFUL. Lowercase gives SAFE. If the text has no letter, the rule makes no decision. It applies to text-only and text + image submissions.
* **ALIGN.** For text + image, ALIGN still runs. Its probability, seeds, threshold and prediction are returned unchanged in the API (`results.text_image`). When the rule decides, the dashboard (built from `report.display`) shows only the CHEM Verdict for text and image. It hides the ALIGN card and ALIGN's score, and shows no confidence for the rule decision. Without a rule decision (no letters, or image only), ALIGN decides, and its card and score are shown.
* **Video GAT.** Its prediction is used unchanged.
* **Overall.** HARMFUL if any component's final decision is HARMFUL. Scores are never averaged.
* **Validation caveat.** The rule is not a model and has not been validated: all 640 val captions are lowercase. ALIGN cannot see capitalization, because CLIP's tokenizer lowercases text. The 74.1% val figure is ALIGN alone.

Tests: `.venv\Scripts\python.exe -m chem_app.tests.test_decision_rule --video-safe <normal clip .avi> --video-harmful <anomaly clip .avi>`

No category scores are shown, because no model outputs categories. Models are reported separately. The overall verdict uses an OR rule ("flagged if any model flags"), and scores are never averaged.

Endpoints: `GET /api/health`, `GET /api/models/status`, `POST /api/models/load` (warm-up), `POST /api/analyze/text-image`, `POST /api/analyze/video`, `POST /api/analyze/audio` (returns 501, unavailable), `POST /api/analyze/multimodal`. Docs: http://127.0.0.1:8000/docs
