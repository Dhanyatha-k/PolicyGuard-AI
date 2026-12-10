# CHEM — Project status (checkpoint 2026-12-10, end of day)

## 1. Current status
- The CHEM web app (`chem_app/`) runs with three models: ALIGN (text + image), Video GAT (visual anomaly) and the unified text model.
- Text in a video is read with Windows built-in OCR (no install). Text-video results are combined by the provisional **Option A** scoring, which the user approved on 2026-12-10.
- The result page shows only:
  - the final verdict (SAFE / HARMFUL) with a short reason;
  - the Combined Risk Ranking Score (/100);
  - the Video GAT score (/100);
  - the Text Severity Score (/100).
- Calculation details are hidden in the UI, but the API still returns them under `report.review_score`.
- Nothing was retrained. Checkpoints, architectures, preprocessing and original thresholds are unchanged.

## 2. Scoring formula and verdict logic (`chem_app/review_score_v4.py`)
**Verdict.** It comes only from the original model decisions and never from the combined score.
- HARMFUL if Video GAT says ANOMALY (P(anomaly) ≥ 0.23), or the text model says HARMFUL_LANGUAGE (any category crosses its own threshold, or the threat argmax is a threat).
- SAFE if every model that produced an output stayed below its threshold.
- NOT ANALYSED if no model produced an output.

**Video score V.** p < 0.23 → 50·p/0.23; p ≥ 0.23 → 50 + 50·(p − 0.23)/0.77, so the threshold maps to 50.

**Text Severity Score T.**
- If harmful language is detected: T = 50 + 50·severity, where severity is the larger of two signals:
  - **hate severity:** the percentile of the model's own MHS severity-head prediction among model-flagged MHS *train* comments (`chem_app/text_severity_reference_v1.json`);
  - **threat explicitness:** P(explicit)/(P(implicit)+P(explicit)).
- If nothing is detected: T = the strongest threshold-normalised category confidence, capped at 49.9.

**Combined Risk Ranking Score (ranking only).** M = max(V, T), m = min(V, T), C = 0.70·M + 0.30·m.
- If one modality is missing, C = the available score. It is not zero-filled, and the screen says so.
- HARMFUL with C < 50 is intended and was accepted by the user.
- The score is heuristic: not calibrated, not validated and not a probability of harm.

## 3. Models and checkpoints
| Model | Checkpoint | Threshold |
|---|---|---|
| ALIGN (HateCLIPper head, CLIP ViT-L/14 inputs) | `p3_hateclipper_align_seed42/43/44.pt` (mean of 3) | 0.15 |
| Video GAT (UCF-Crime normal vs anomaly) | `model/checkpoints/baseline_video_gat.pt` (architecture `model/gat_model_pre_v7.py`) | 0.23 |
| Unified text model (toxic-bert + roberta-base features, MLP) | `E:\policy-guard-data\chem_text_unified_v1\checkpoints_v2\unified_mlp_v2_toxic_bert+roberta_base_seed42/43/44.pt` | per-head ensemble thresholds from `predictions_v2\..._val.pt` |

## 4. Files changed today
Per-file backups sit next to each file as `*.bak_20261209`, `*.bak_20261210_*`.

**New:**
- `chem_app/review_score.py`, `review_score_v2.py`, `review_score_v3.py`: superseded scoring versions, kept unused.
- `chem_app/review_score_v4.py`: the live scoring.
- `chem_app/text_severity_reference_v1.json` and `chem_app/tools/build_text_severity_reference.py`.
- `chem_app/fusion_display.py`.
- `chem_app/prep_text_video/ocr_windows.py` and `ocr_windows.ps1`.
- `chem_app/prep_text_video/text_video_fusion_v2.py`.
- `chem_app/inference/text_model_inference.py`.
- `chem_app/tools/make_subtitled_test_video.py`.
- Tests: `chem_app/tests/test_review_score*.py` (v1–v4), `check_text_model_parity.py`, `check_ocr_lowercase.py`, `prep_text_video/tests/test_fusion_v2.py`.

**Edited:**
- `chem_app/config.py`, `chem_app/inference/registry.py`.
- `chem_app/api/main.py`: imports `review_score_v4`.
- `chem_app/frontend/index.html`, `assets/app.js`, `assets/app.css`.
- `chem_app/inference/text_model_inference.py`: now also returns the existing severity head. Probabilities are unchanged.

## 5. Tests and results (latest run, 2026-12-10 checkpoint)
| Test | Result |
|---|---|
| `chem_app.tests.test_review_score_v4` (option A rules) | 17/17 PASS |
| `chem_app.prep_text_video.tests.test_fusion_v2` | 16/16 PASS |
| `chem_app.prep_text_video.tests.test_prep_text_video` | 26/26 PASS |
| `chem_app.tests.smoke_test_api --video Assault015` | 17/18 (8i fails by design: text-only now goes to the text model) |
| Text-model parity vs trainer val predictions | PASS (max diff 5e-7; severity head 2e-6) |

**Live API checks:**
- Arrest010 + "Have a nice afternoon": HARMFUL, C 40.5.
- Normal390 + "See you at the market tomorrow": SAFE, C 22.7.
- Assault015 + "I will find you and kill you tonight": HARMFUL, C 97.7.

**Frontend:** the 5 requested cases plus the weak-anomaly case were consistent, and the browser console showed no errors.

## 6. Known issues
- Video GAT flags 18.1% of normal validation videos (87.0% of anomaly videos).
- The text *insult* head fires on 94% of MHS "neutral" texts and 46% of counter-speech. This is the main source of false HARMFUL verdicts.
- The text threat head uses argmax with no threshold, so short benign text can be flagged. For example, lowercased OCR of "have a great day everyone" scored explicit threat 46.8%.
- Severity is coarse:
  - 15% of mild insults still score ≥ 90;
  - strong hate and explicit threats both reach 99.9–100;
  - threat explicitness measures directness, not how severe the threatened harm is.
- No paired video + text harm labels exist, so the fusion weights and the ranking score are unvalidated.
- OCR lowercases text (`OCR_LOWERCASE = True`); the user has not yet decided whether to keep it.
- Audio / Whisper is not integrated.
- `git` is not available in this PowerShell environment, so nothing was committed. The changes are saved on disk and in the snapshots below.

## 7. Backups
- `E:\policy-guard-data\backups\chem_app_backup_20261210_optionA`: the state before Option A, 57 files, SHA-256 verified.
- `E:\policy-guard-data\backups\chem_app_checkpoint_20261210_endofday`: the current state, 67 files, SHA-256 verified.

## 8. Restart commands (from `C:\Users\HP\OneDrive\Desktop\policy-guard-ai`)
The backend also serves the frontend.

```powershell
.venv\Scripts\python.exe -m uvicorn chem_app.api.main:app --host 127.0.0.1 --port 8000
```

Then open http://127.0.0.1:8000/ and press "Load models", or run:

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/models/load -TimeoutSec 600
```

Run the tests with:

```powershell
.venv\Scripts\python.exe -m chem_app.tests.test_review_score_v4
.venv\Scripts\python.exe -m chem_app.prep_text_video.tests.test_fusion_v2
.venv\Scripts\python.exe -m chem_app.tests.smoke_test_api --video "E:\policy-guard-data\chem_ucf_val_test_collection\avi\Assault\Assault__Assault015_x264.avi"
```

## 9. Next recommended steps
1. Decide on OCR lowercasing.
2. Reduce text false positives without retraining the encoders. For example, review whether the insult/humiliate heads should flag on their own. This is a policy decision, made using validation data only.
3. If approved, run a one-time evaluation on the datasets' own test splits for final reporting only, not for tuning.
4. For real fusion validation, get paired video + text harm data (e.g. MultiHateClip or HateMM; download needs approval).
5. Update `smoke_test_api.py` check 8i to match the current text-only behaviour.
6. Commit the changes to git once git is available.
