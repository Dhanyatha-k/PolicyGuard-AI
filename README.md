# PolicyGuard AI (CHEM)

**Policy-aware multimodal harmful-content moderation with temporal reasoning and explainability.**

PolicyGuard AI is a final-year engineering research project. Its internal code name is
**CHEM** (Compositional Harm Emergence Modeling), so most folders and files start with `chem_`.
It analyses text, images (memes) and video, reports each model's decision separately, and
explains which model fired and why.

> **Scope.** This is a defensive content-moderation research system. It is built to *detect and
> explain* harmful content, not to produce it. The models are research prototypes and are **not**
> ready for production moderation.

---

## Contents

1. [Overview](#1-overview)
2. [Problem statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Key features](#4-key-features)
5. [System architecture](#5-system-architecture)
6. [Project workflow](#6-project-workflow)
7. [Modalities](#7-modalities)
8. [Models](#8-models)
9. [Technology stack](#9-technology-stack)
10. [Folder structure](#10-folder-structure)
11. [Datasets](#11-datasets)
12. [Installation and environment setup](#12-installation-and-environment-setup)
13. [Running the backend and frontend](#13-running-the-backend-and-frontend)
14. [Training and inference](#14-training-and-inference)
15. [API endpoints](#15-api-endpoints)
16. [Testing](#16-testing)
17. [Current results](#17-current-results)
18. [Implementation status and known limitations](#18-implementation-status-and-known-limitations)
19. [Future enhancements](#19-future-enhancements)
20. [Contributors and acknowledgements](#20-contributors-and-acknowledgements)

---

## 1. Overview

Harm online is often **multimodal**: a caption that is harmless alone can become hateful when it is
paired with a particular image, and violence in a video only shows up across several frames.
PolicyGuard AI combines:

- a **text + image (meme) classifier** ("ALIGN", a Hate-CLIPper-style head on frozen CLIP ViT-L/14 features),
- a **video anomaly classifier** (a Graph Attention Network over sampled video frames, trained on UCF-Crime),
- a **unified multi-task text model** for threats and hate speech (training in progress),
- a **FastAPI backend** and a **browser dashboard** that show each model's output separately,
- explainability, policy-mapping and graph-building modules from the original CHEM design.

## 2. Problem statement

Unimodal moderation tools score text or images in isolation and miss harm that emerges from the
combination of modalities (for example a benign photo plus a benign caption that together form a
hateful meme), or from the temporal sequence of video frames. Moderators also need to know *why*
something was flagged and which platform policy it relates to. PolicyGuard AI studies how to detect
such harm per modality, combine the signals honestly, and explain the decision.

## 3. Objectives

- Detect hateful text + image memes using joint image-text representations.
- Detect anomalous / violent events in video using temporal graph reasoning over frames.
- Detect threats (explicit and implicit) and hate speech in text with one multi-task model.
- Keep every model's output, threshold and evaluation split traceable; never average scores from
  models that measure different things.
- Explain decisions (per-model probabilities, thresholds, and the CHEM explainability modules).
- Map harm categories to platform policy clauses via a single configuration file
  (`policy/policy_config.json`).

## 4. Key features

Implemented and working:

- **Text + image analysis** with the ALIGN 3-seed ensemble (served by the web app).
- **Video analysis** with the baseline Video GAT (served by the web app).
- **FastAPI backend** (`chem_app/api/main.py`) with health, model-status and analysis endpoints.
- **Web dashboard** (`chem_app/frontend/`) served by the backend.
- **Decision layer** (`chem_app/decision.py`): one report object, OR rule across models, scores never averaged.
- **Reproducible evaluation protocol** (`chem_eval/protocol.py`) and a results log (`CHEM_results_log.md`).
- **Frame extraction for future OCR** (`chem_app/prep_text_video/frame_extractor.py`, OpenCV only).

Implemented as code but **not connected** to the web app:

- Provisional text-video fusion rule (`chem_app/prep_text_video/text_video_fusion.py`).
- Original CHEM pipeline: encoders, Content Composition Graph builder, harm pattern library,
  SHAP / GNNExplainer explainability, legacy API (`api/app.py`) and legacy UI (`static/index.html`).
- Qwen2-VL-2B LoRA fine-tuning scripts for Kaggle (`chem_vlm/`).

In progress / planned: see [section 18](#18-implementation-status-and-known-limitations).

## 5. System architecture

```
                    +-------------------------------------------+
  Browser  ------>  |  chem_app/frontend (HTML/CSS/JS dashboard) |
                    +---------------------+---------------------+
                                          | HTTP (multipart form)
                    +---------------------v---------------------+
                    |   FastAPI backend: chem_app/api/main.py   |
                    +----+----------------+----------------+----+
                         |                |                |
          text + image   |         video  |         audio  |  (no model: returns 501)
                         v                v
     chem_app/inference/align_inference.py   chem_app/inference/video_gat_inference.py
     CLIP ViT-L/14 (frozen) -> text & image   16 frames -> encoders/video_encoder.py
     embeddings -> Hate-CLIPper "align" head  -> graph/graph_builder.py -> GAT
     (3 seeds, mean prob, threshold 0.15)      (model/gat_model_pre_v7.py, thr 0.23)
                         |                |
                         +-------+--------+
                                 v
                    chem_app/decision.py  (per-model results + OR rule -> report)
                                 v
                         JSON report -> dashboard

  Not yet connected:
    chem_text/  unified text model (threat + hate speech heads)   [training in progress]
    chem_app/prep_text_video/frame_extractor.py -> (future OCR) -> text model
    chem_app/prep_text_video/text_video_fusion.py  (provisional OR rule)
```

## 6. Project workflow

1. **Data preparation.** Hateful Memes splits are built by `chem_eval/make_splits_v1.py`
   (protocol v1). ThreatCore and Measuring Hate Speech are cleaned and split by
   `data/prepare_text_datasets_v1.py`. UCF-Crime sequences are processed by `model/video_train.py`.
2. **Feature extraction.** CLIP ViT-L/14 image and text embeddings for memes
   (`chem_eval/extract_features_clipL14_resumable.py`); frozen toxic-bert / roberta-base text
   features for the text model (`chem_text/extract_text_features_v1.py`).
3. **Training.** Small heads are trained on cached features (`chem_eval/train_hateclipper_p3.py`,
   `chem_text/train_unified_text_v2.py`); the Video GAT is trained by `model/video_train.py`.
4. **Model selection on validation only.** Thresholds and checkpoints are chosen on validation (or an
   inner-dev split of train). Test splits are held out and are not used for selection.
5. **Serving.** `chem_app` loads the chosen checkpoints read-only and serves them over FastAPI.
6. **Decision and explanation.** `chem_app/decision.py` builds one report with each model's
   probability, threshold and prediction, plus the overall verdict (HARMFUL if any model flags).

## 7. Modalities

### Text analysis
- **Served today:** text is analysed together with an image by ALIGN. **Text alone is not analysed**
  by the web app (it returns `not_analyzed`), because no text-only model is connected yet.
- **In progress:** the unified multi-task text model (`chem_text/`) trained on ThreatCore and
  Measuring Hate Speech, with heads for threat type (non / implicit / explicit), five hate-speech
  dimensions (hate, insult, humiliate, violence, dehumanize), a hate-speech score, and target groups.
- A capitalization-based "text policy rule" exists in `chem_app/decision.py` but is **disabled**
  (`TEXT_POLICY_RULE_ENABLED = False` in `chem_app/config.py`). It is not a model and was never validated.

### Image analysis
- Images are analysed by ALIGN together with their caption text. Image-only requests run ALIGN with
  empty text and return a warning. There is no separate image-only harm model.

### Video analysis
- The Video GAT samples 16 frames, encodes them (`encoders/video_encoder.py`), builds a graph
  (`graph/graph_builder.py`) and classifies it with a GAT. It is a **UCF-Crime normal vs anomaly**
  detector: "anomaly" means a crime/abnormal event of the UCF-Crime type, not every kind of policy harm.

### OCR and extracted text processing
- **Prepared, not complete.** `chem_app/prep_text_video/frame_extractor.py` samples video frames at
  1–2 fps and saves full frames plus a bottom subtitle strip as PNG, ready for OCR.
- **No OCR engine is installed or integrated yet** (EasyOCR or Tesseract are candidates).

### Audio
- **No trained audio model exists.** `encoders/audio_encoder.py` is a heuristic from the original CHEM
  design (Whisper transcript + text toxicity + acoustic statistics). The API returns 501 for audio.

### Multimodal integration and final harm assessment
- The web app runs each available model separately and reports each result with its own threshold.
- **Overall verdict = HARMFUL if any model's prediction is HARMFUL** (OR rule). Probabilities from
  different models are **never averaged**, because they measure different things.
- `chem_app/prep_text_video/text_video_fusion.py` contains a **provisional, unconnected** text-video
  OR rule with outcomes `FLAG_FOR_REVIEW` / `NO_SIGNAL_FIRED` / `NOT_ANALYZED`. It is not trained or
  validated (no paired, labelled text-video data exists in this project).
- No trained cross-modal fusion model exists yet.

## 8. Models

### ALIGN (text + image)
- **What it is:** the "align" variant of a Hate-CLIPper-style head (`HateClipperHead` in
  `chem_eval/train_hateclipper_p3.py`). The text and image embeddings are each projected to 1024
  dimensions and multiplied element-wise; an MLP then predicts P(hateful).
- **Note on the name:** "ALIGN" here is the name of this fusion variant. It is **not** Google's ALIGN
  model. Inputs are embeddings from **OpenAI CLIP ViT-L/14** (frozen).
- **Checkpoints:** `model/checkpoints/p3_hateclipper_align_seed42.pt`, `..._seed43.pt`, `..._seed44.pt`
  (not in this repository). The app averages the three seeds' probabilities.
- **Threshold:** 0.15, chosen on the validation split.
- **Inference code:** `chem_app/inference/align_inference.py`.

### Video GAT
- **What it is:** a Graph Attention Network (`model/gat_model_pre_v7.py` architecture) over a graph
  built from 16 sampled frames, trained by `model/video_train.py` on UCF-Crime normal vs anomaly.
- **Checkpoint:** `model/checkpoints/baseline_video_gat.pt` (not in this repository).
- **Threshold:** 0.23.
- **Inference code:** `chem_app/inference/video_gat_inference.py`.

### Unified text model (in progress)
- **What it is:** one multi-task MLP on frozen text features (toxic-bert and roberta-base,
  `chem_text/extract_text_features_v1.py`), trained by `chem_text/train_unified_text_v1.py` /
  `train_unified_text_v2.py` on ThreatCore + Measuring Hate Speech. Labels a dataset lacks are masked.
- **Status:** feature extraction and training are **in progress**. No results are reported yet, and it
  is not connected to the web app.

### Other models in the code base
- **Original CHEM GAT** (`model/gat_model.py`, `model/train.py`) over a Content Composition Graph.
- **Text-image fusion MLPs** (`model/text_image_fusion.py`, `chem_eval/train_fusion_p1.py`, `train_fusion_p2.py`).
- **Experiments E1–E3** (`chem_eval/run_e1_supcon.py`, `run_e2_gated.py`, `run_e3_tags.py`): none beat ALIGN.
- **Qwen2-VL-2B + LoRA** (`chem_vlm/`): Kaggle training scripts prepared; no results are reported here.

## 9. Technology stack

- **Language:** Python 3.11 (backend, ML), HTML / CSS / JavaScript (frontend).
- **Deep learning:** PyTorch, PyTorch Geometric, OpenAI CLIP, Hugging Face Transformers.
- **Data / ML:** NumPy, pandas, scikit-learn, SciPy, NetworkX, OpenCV.
- **Explainability:** SHAP, GNNExplainer (PyTorch Geometric).
- **Serving:** FastAPI, Uvicorn, python-multipart.
- **Testing:** pytest and script-based checks.
- **Experiment tracking:** Weights & Biases (optional).
- **Platform used for development:** Windows 11, CPU only (the VLM scripts target a Kaggle T4 GPU).

## 10. Folder structure

```
PolicyGuard-AI/
├── chem_app/                  # Current web app (FastAPI backend + dashboard)
│   ├── api/main.py            #   FastAPI routes
│   ├── config.py              #   checkpoint paths, thresholds, limits, feature flags
│   ├── decision.py            #   final report / OR-rule decision layer
│   ├── inference/             #   ALIGN and Video GAT inference wrappers, model registry
│   ├── frontend/              #   index.html + assets/app.js + assets/app.css
│   ├── prep_text_video/       #   frame extractor (for OCR) + provisional text-video fusion (unconnected)
│   ├── tests/                 #   API smoke test, decision-rule tests
│   ├── tools/                 #   build UCF validation test videos
│   └── README_RUN.md          #   how to run the app
├── chem_eval/                 # Hateful Memes protocol, feature extraction, ALIGN training, experiments
├── chem_text/                 # Unified text model: feature extraction, training, stress test
├── chem_vlm/                  # Qwen2-VL-2B LoRA scripts and notebook for Kaggle
├── model/                     # GAT models, Video GAT training, text-image fusion, harm scorer
├── encoders/                  # Text, image, audio and video encoders (original CHEM design)
├── graph/                     # Content Composition Graph builder, edge types, visualisation
├── harm_pattern_library/      # Subgraph mining, pattern tagging, library builder
├── explainability/            # SHAP, GNNExplainer, report generator
├── evaluate/                  # Metrics, ablation study, zero-shot evaluation
├── policy/policy_config.json  # Harm categories, policy clauses and coefficients
├── api/                       # Legacy CHEM FastAPI service (app.py)
├── static/index.html          # Legacy UI for the legacy API
├── data/                      # Dataset helper scripts only (datasets are NOT in the repo)
├── utils/                     # Config loader, embedding helpers
├── tests/                     # pytest tests for config and policy consistency
├── *.py (root)                # Audit / evaluation / threshold scripts used during development
├── CHEM_*.md                  # Experiment plans, diagnostics and the results log
├── requirements.txt
└── README.md
```

Not included in the repository (see `.gitignore`): `.venv/`, all datasets under `data/`, extracted
features, `model/checkpoints/`, `backups/`, `wandb/`, caches and generated CSV tables.

## 11. Datasets

**No dataset files are included in this repository.** Each dataset must be obtained separately from
its official source and used under its own licence. Some scripts contain absolute Windows paths from
the original machine (for example `E:\policy-guard-data\...` or `C:\Users\...`); change these to your
own paths.

### Hateful Memes (Facebook AI)
- **Purpose:** training and evaluating the text + image (meme) models, including ALIGN.
- **Labels:** binary, hateful (1) vs not hateful (0), for each image + caption pair.
- **Splits used (protocol v1, `chem_eval/make_splits_v1.py`):** train 8,500; val 640
  (dev_seen 500 + 140 unique dev_unseen memes); test_unseen 2,000; test_seen 1,000. Phase-2 labels.
- **Source:** Meta AI / DrivenData Hateful Memes challenge. Requires accepting the dataset licence.
- **How to obtain:** register and download from the official challenge page, then place it under
  `data/hateful_memes/` (see `data/download_datasets.py` for the expected layout).
- **Licence / restrictions:** the Hateful Memes dataset licence terms apply (images are licensed from
  Getty Images). **Do not redistribute the images.**
- **Known gap:** 433 images were missing in the local copy (26 in dev_unseen, 407 in test_unseen);
  rows without images are excluded, so the val figures use 614 memes.

### ThreatCore
- **Purpose:** threat detection heads of the unified text model.
- **Labels:** non-threat, implicit threat, explicit threat (21,764 rows; 7,546 explicit, 4,921 implicit,
  9,297 non). About 6,073 rows are LLM-generated, so results should also be reported on the original rows.
- **Source:** https://github.com/DavideBruni/ThreatCore (`ThreatCore_data.csv`).
- **Licence:** Apache-2.0.
- **Preparation:** `data/prepare_text_datasets_v1.py` (dedupe, seed-42 stratified 70/15/15 split).

### Measuring Hate Speech (MHS, UC Berkeley D-Lab)
- **Purpose:** hate-speech heads of the unified text model.
- **Labels:** per-rater items (0–4) for hate speech, insult, humiliation, violence, dehumanization,
  a continuous `hate_speech_score`, and target identity groups (race, religion, origin, gender,
  sexuality, age, disability, politics). Aggregated per comment (39,565 comments, 135,556 ratings).
- **Source:** Hugging Face `ucberkeley-dlab/measuring-hate-speech`.
- **Licence:** CC BY 4.0 (attribution required).
- **Preparation:** `data/prepare_text_datasets_v1.py`.

### UCF-Crime
- **Purpose:** training and evaluating the Video GAT (normal vs anomaly).
- **Labels:** normal vs anomalous video; anomaly classes include Abuse, Arrest, Arson, Assault,
  Burglary, Explosion, Fighting, Road Accident, Robbery, Shooting, Shoplifting, Stealing, Vandalism.
- **Version used:** a Kaggle frame-level version (64×64 PNG frames in 1,900 sequences, every 10th
  frame). Splits used by `model/video_train.py`: 1,288 train / 322 val / 290 test sequences.
- **Source:** University of Central Florida (Sultani et al., CVPR 2018); Kaggle mirrors.
- **Licence:** for academic research use only.

### Not used / not downloaded
- **Fine-Grained Hateful Memes labels:** not downloaded and not used.
- **HOD:** not downloaded and not used.

## 12. Installation and environment setup

Tested on Windows 11 with **Python 3.11.9** (CPU).

```powershell
git clone https://github.com/Dhanyatha-k/PolicyGuard-AI.git
cd PolicyGuard-AI
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install opencv-python
```

`requirements.txt` lists minimum versions. Versions in the development environment were:

| Package | Version | Package | Version |
|---|---|---|---|
| torch | 2.13.0 | transformers | 4.39.3 |
| torchvision | 0.28.0 | clip (OpenAI, from GitHub) | 1.0 |
| torch-geometric | 2.8.0.post1 | fastapi | 0.141.1 |
| numpy | 2.4.6 | uvicorn | 0.52.4 |
| pandas | 3.0.5 | python-multipart | 0.0.32 |
| scikit-learn | 1.9.0 | opencv-python | 5.0.0.93 |
| scipy | 1.17.1 | pillow | 12.3.0 |
| shap | 0.51.0 | networkx | 3.6.1 |
| openai-whisper | 20250625 | librosa | 0.11.0 |
| huggingface_hub | 0.36.2 | pytest | 9.1.1 |
| wandb | 0.28.2 | matplotlib | 3.11.1 |

Notes:
- `opencv-python` is used by the video pipeline and frame extractor but is not yet listed in `requirements.txt`.
- CLIP ViT-L/14 weights are downloaded by the `clip` package on first use to `~/.cache/clip/ViT-L-14.pt`.
- The Qwen2-VL scripts need a newer `transformers` and `peft`; they are meant to run on Kaggle.
- No `.env` file or API key is required to run the app.

### Model checkpoints

Checkpoints are **not** in the repository. To run the web app you need, in `model/checkpoints/`:

- `p3_hateclipper_align_seed42.pt`, `p3_hateclipper_align_seed43.pt`, `p3_hateclipper_align_seed44.pt`
- `baseline_video_gat.pt` and `video_baseline_results.json`

Get them from the project owner, or re-train them (section 14).

## 13. Running the backend and frontend

From the repository root:

```powershell
.venv\Scripts\python.exe -m uvicorn chem_app.api.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/ (the backend also serves the dashboard). Interactive API docs:
http://127.0.0.1:8000/docs

Optional: serve the frontend separately (it calls the API on port 8000):

```powershell
.venv\Scripts\python.exe -m http.server 5500 -d chem_app\frontend
```

More details: `chem_app/README_RUN.md`.

## 14. Training and inference

All training scripts read their inputs from local dataset / feature folders; check the path
constants at the top of each script before running.

| Step | Command (from repo root) |
|---|---|
| Build Hateful Memes protocol-v1 splits | `.venv\Scripts\python.exe chem_eval\make_splits_v1.py` |
| Extract CLIP ViT-L/14 features | `.venv\Scripts\python.exe chem_eval\extract_features_clipL14_resumable.py` |
| Train ALIGN / CROSS heads (3 seeds) | `.venv\Scripts\python.exe chem_eval\train_hateclipper_p3.py` |
| Train the Video GAT on UCF-Crime | `.venv\Scripts\python.exe model\video_train.py` |
| Prepare ThreatCore + MHS | `.venv\Scripts\python.exe data\prepare_text_datasets_v1.py` |
| Extract frozen text features | `.venv\Scripts\python.exe chem_text\extract_text_features_v1.py` |
| Train the unified text model | `.venv\Scripts\python.exe chem_text\train_unified_text_v2.py` |
| Extract frames for OCR | `.venv\Scripts\python.exe -m chem_app.prep_text_video.frame_extractor --video <file> --out <folder> --fps 1` |

Run each script with `--help` first where supported. The ALIGN, Video GAT and text scripts are
CPU-friendly because they train small heads on cached features; feature extraction is the slow part
(CLIP ViT-L/14 extraction took about 4.6 hours for Hateful Memes on the development CPU).

**Evaluation rule used in this project:** thresholds and checkpoints are selected on validation (or an
inner-dev split of train) only. Test splits are not used for model or threshold selection.

## 15. API endpoints

Current app (`chem_app/api/main.py`):

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Liveness check |
| GET | `/api/models/status` | Which models are available / loaded |
| POST | `/api/models/load` | Warm up (load) the models |
| POST | `/api/analyze/text-image` | Text + image (or image only) through ALIGN |
| POST | `/api/analyze/video` | Video through the Video GAT |
| POST | `/api/analyze/audio` | Returns 501: no audio model |
| POST | `/api/analyze/multimodal` | Any combination; returns per-model results and the overall report |
| GET | `/` | Dashboard |

Legacy CHEM API (`api/app.py`, not used by the current dashboard): `GET /`, `GET /health`, `POST /analyze`.

## 16. Testing

```powershell
# Unit tests for configuration and policy consistency
.venv\Scripts\python.exe -m pytest tests

# Synthetic tests for the frame extractor and provisional text-video fusion
.venv\Scripts\python.exe -m chem_app.prep_text_video.tests.test_prep_text_video

# Decision-layer tests (needs the checkpoints; uses validation clips)
.venv\Scripts\python.exe -m chem_app.tests.test_decision_rule --video-safe <normal .avi> --video-harmful <anomaly .avi>

# API smoke test (start the backend first)
.venv\Scripts\python.exe -m chem_app.tests.smoke_test_api --video <any .avi/.mp4>
```

## 17. Current results

Only verified, recorded numbers are listed. Full details are in `CHEM_results_log.md`.

| Model | Data / split | Threshold | Accuracy | Other metrics |
|---|---|---|---|---|
| ALIGN, 3-seed ensemble | Hateful Memes val, protocol v1 (614 memes with images) | 0.15 (val) | **74.1%** | F1 0.658, AUROC 0.799 |
| Video GAT (baseline) | UCF-Crime val (322 sequences) | 0.23 | **84.5%** | F1 0.849, AUC 0.904 |
| Unified text model | ThreatCore + MHS | – | in progress | in progress |

Important context:
- **ALIGN has not yet been scored on the Hateful Memes test sets** (test_seen / test_unseen are held out).
  The 140 extra val memes from dev_unseen are all non-hateful; on the balanced dev_seen-500 subset the
  ensemble scores 72.0%. Its probabilities are over-confident.
- Other text-image heads scored lower on the same val split (e.g. CROSS variant 71.8%, CLIP ViT-L/14
  fusion MLP 70.4%); experiments E1–E3 did not beat ALIGN.
- The Video GAT validation clips were reconstructed from frame sequences, and the result is for
  UCF-Crime normal vs anomaly only. `video_baseline_results.json` also records a test accuracy of
  81.4% (AUC 0.885) from the training run.

## 18. Implementation status and known limitations

| Component | Status |
|---|---|
| ALIGN text + image model | Implemented, served |
| Video GAT | Implemented, served |
| FastAPI backend + dashboard | Implemented |
| Unified text model | Training in progress, not connected |
| Text-only analysis in the app | Not available yet (returns `not_analyzed`) |
| OCR | Frame extraction ready; no OCR engine installed |
| Text-video fusion | Provisional rule written, not connected, not validated |
| Audio model | Not implemented (heuristic encoder only) |
| Trained cross-modal fusion | Not implemented |
| Capitalization text policy rule | In code, **disabled** |
| Qwen2-VL-2B LoRA | Scripts prepared; no results reported |

Known limitations:
- ALIGN is a hateful-meme model: it can miss plain text threats (for example a direct threat with a
  neutral image), and CLIP truncates text to 77 tokens while the app accepts up to 2,000 characters.
- No model outputs fine-grained harm categories yet, so the dashboard shows binary decisions only.
- The Video GAT detects UCF-Crime-style anomalies, not general policy violations, and was trained on
  low-resolution 64×64 frames.
- Hateful Memes is missing 433 images locally; ThreatCore's implicit threats are mostly LLM-generated.
- Several scripts contain absolute Windows paths from the development machine.

## 19. Future enhancements

- Finish and evaluate the unified text model, then connect it as the text-only route.
- Add OCR (EasyOCR or Tesseract) on extracted frames and route the text to the text model.
- Validate a text-video fusion rule on paired, labelled data before connecting it.
- One-time final evaluation of ALIGN on the held-out Hateful Memes test sets.
- Qwen2-VL-2B LoRA fine-tuning on Kaggle for text + image.
- Stacking fusion on out-of-fold predictions; probability calibration.
- A trained audio model (speech transcript + acoustic features).
- Category-level outputs mapped to `policy/policy_config.json`.

## 20. Contributors and acknowledgements

- Project team: PolicyGuard AI / CHEM final-year project contributors.
- Datasets: Meta AI Hateful Memes; ThreatCore (D. Bruni et al.); Measuring Hate Speech
  (UC Berkeley D-Lab); UCF-Crime (Sultani, Chen and Shah, CVPR 2018).
- Models and libraries: OpenAI CLIP; Hate-CLIPper (Kumar and Nandakumar, 2022) for the align/cross
  fusion idea; Hugging Face Transformers (unitary/toxic-bert, roberta-base); PyTorch Geometric;
  FastAPI; SHAP.

Please respect each dataset's licence when using this code.
