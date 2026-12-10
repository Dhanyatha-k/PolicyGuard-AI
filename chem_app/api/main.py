"""
CHEM FastAPI backend (new app; the older api/app.py is left untouched).

    .venv\\Scripts\\python.exe -m uvicorn chem_app.api.main:app --host 127.0.0.1 --port 8000

Routes only validate, spool uploads to a temp folder, call chem_app.inference.*, and clean up.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
import traceback
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from chem_app import config
from chem_app.decision import build_report
from chem_app.fusion_display import build_fusion_display
from chem_app.inference import registry
from chem_app.prep_text_video.ocr_windows import run_ocr
from chem_app.prep_text_video.text_video_fusion_v2 import fuse_v2
from chem_app.review_score_v4 import compute_review_score  # option A: 70/30 ranking score, verdict from model decisions (user-approved 2026-12-10)

# TEST HOOK (off by default): while this file exists, the text-model call raises, so the "text model failed"
# path can be tested end to end without touching the model. Delete the file to return to normal.
SIMULATE_TEXT_FAILURE_FLAG = os.path.join(config.REPO_ROOT, "chem_app", "SIMULATE_TEXT_MODEL_FAILURE.flag")

app = FastAPI(title="CHEM Multimodal Policy Analyzer API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["*"],
    allow_headers=["*"],
)


class APIError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


@app.exception_handler(APIError)
async def _api_error(_, exc: APIError):
    return JSONResponse(status_code=exc.status, content={"ok": False, "error": {"code": exc.code,
                                                                               "message": exc.message}})


@app.exception_handler(HTTPException)
async def _http_error(_, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"ok": False, "error": {"code": "http_error",
                                                                                    "message": str(exc.detail)}})


# ---------------------------------------------------------------------------- upload helpers
def _ext(upload: UploadFile) -> str:
    return os.path.splitext(upload.filename or "")[1].lower()


def _spool(upload: UploadFile, workdir: str, allowed: set, max_bytes: int, kind: str) -> str:
    ext = _ext(upload)
    if ext not in allowed:
        raise APIError(415, f"unsupported_{kind}_format",
                       f"Unsupported {kind} format '{ext or 'none'}'. Allowed: {', '.join(sorted(allowed))}.")
    path = os.path.join(workdir, f"{kind}{ext}")
    size = 0
    with open(path, "wb") as out:
        while True:
            chunk = upload.file.read(1 << 20)
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                raise APIError(413, f"{kind}_too_large", f"The {kind} is larger than {max_bytes // (1024 * 1024)} MB.")
            out.write(chunk)
    if size == 0:
        raise APIError(400, f"empty_{kind}", f"The uploaded {kind} file is empty.")
    return path


def _check_image(path: str) -> Dict[str, Any]:
    from PIL import Image
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            w, h = im.size
            im.convert("RGB").load()
        return {"width": w, "height": h}
    except Exception:
        raise APIError(415, "invalid_image", "The image file could not be decoded (corrupt or not an image).")


def _clean_text(text: Optional[str]) -> str:
    text = (text or "").strip()
    if len(text) > config.MAX_TEXT_CHARS:
        raise APIError(400, "text_too_long", f"Text is longer than {config.MAX_TEXT_CHARS} characters.")
    return text


def _has_file(f: Optional[UploadFile]) -> bool:
    return f is not None and bool(f.filename)


def _run(model_name: str, fn, *args) -> Dict[str, Any]:
    """Call a model; map missing checkpoints / bad input / crashes to clear errors."""
    try:
        return fn(*args)
    except FileNotFoundError as exc:
        raise APIError(503, "model_unavailable", f"{model_name} is unavailable: {exc}")
    except ValueError as exc:
        raise APIError(422, "invalid_input", str(exc))
    except APIError:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise APIError(500, "inference_error", f"{model_name} inference failed: {type(exc).__name__}: {exc}")


def _video_text_fusion(text: str, vid_path: Optional[str], img_path: Optional[str],
                       video_entry: Optional[Dict[str, Any]], work: str):
    """Text branch (typed text and/or conditional OCR of the video) -> unified text model -> Fusion V2.
    Video GAT has already run unchanged; its output is only read here."""
    t0 = time.time()
    sources: List[Dict[str, Any]] = []
    if text and (vid_path or not img_path):
        sources.append({"source": "typed", "status": "pending",
                        "segments": [{"text": text, "start_s": None, "end_s": None}]})
    if vid_path:
        if config.OCR_ENABLED:
            ocr = run_ocr(vid_path, work)
            entry = {"source": "ocr", "status": "pending" if ocr["status"] == "analyzed" else ocr["status"],
                     "segments": ocr["segments"], "details": ocr.get("details"), "error": ocr.get("error")}
            if ocr["status"] == "failed":
                print("OCR failed:", ocr.get("error"))
            sources.append(entry)
        else:
            sources.append({"source": "ocr", "status": "disabled", "segments": []})
    pending = [s for s in sources if s["status"] == "pending"]
    if pending:
        texts = [seg["text"] for s in pending for seg in s["segments"]]
        try:
            if os.path.exists(SIMULATE_TEXT_FAILURE_FLAG):
                raise RuntimeError("simulated failure (test flag file SIMULATE_TEXT_MODEL_FAILURE.flag is present)")
            outs = registry.TEXT_MODEL.predict(texts)
            i = 0
            for s in pending:
                for seg in s["segments"]:
                    seg["result"] = outs[i]
                    i += 1
                s["status"] = "analyzed"
        except Exception as exc:
            traceback.print_exc()
            for s in pending:
                s["status"], s["error"] = "failed", f"Text model failed: {type(exc).__name__}: {exc}"
    if video_entry and video_entry.get("status") == "analyzed":
        v_in = {"status": "analyzed", "result": video_entry["result"]}
    elif video_entry:
        v_in = {"status": "failed", "error": (video_entry.get("error") or {}).get("message", "Video GAT failed")}
    else:
        v_in = None
    fusion = fuse_v2(v_in, sources)
    analysed = [s for s in sources if s["status"] == "analyzed"]
    entry = {"status": "analyzed" if analysed else ("error" if any(s["status"] == "failed" for s in sources)
                                                     else "not_analyzed"),
             "inputs": [s["source"] for s in sources],
             "result": {"model": registry.TEXT_MODEL.name, "model_full_name": registry.TEXT_MODEL.full_name,
                        "sources": sources, "seconds": round(time.time() - t0, 2)}}
    if entry["status"] == "error":
        entry["error"] = {"code": "text_branch_failed",
                          "message": "; ".join(s.get("error") or "" for s in sources if s["status"] == "failed")}
    elif entry["status"] == "not_analyzed":
        entry["reason"] = "No text was available (no typed text, and no visible text found in the video)."
    return fusion, entry


# ---------------------------------------------------------------------------- routes
@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"ok": True, "service": "chem-app", "time": time.strftime("%Y-%m-%dT%H:%M:%S")}


@app.get("/api/models/status")
def models_status() -> Dict[str, Any]:
    return {"ok": True, "models": registry.models_status()}


@app.post("/api/models/load")
def models_load() -> Dict[str, Any]:
    """Optional warm-up so the first analysis is not slow."""
    out = {}
    for key, m in (("text_image", registry.ALIGN), ("video", registry.VIDEO_GAT), ("text_model", registry.TEXT_MODEL)):
        try:
            m.load()
            out[key] = "loaded"
        except Exception as exc:
            out[key] = f"failed: {type(exc).__name__}: {exc}"
    return {"ok": True, "load": out, "models": registry.models_status()}


@app.post("/api/analyze/text-image")
def analyze_text_image(text: Optional[str] = Form(None), image: Optional[UploadFile] = File(None)):
    text = _clean_text(text)
    if not _has_file(image):
        raise APIError(422, "image_required",
                       "ALIGN analyses text together with an image. Upload an image (text is optional).")
    work = tempfile.mkdtemp(prefix="chem_app_")
    try:
        p = _spool(image, work, config.IMAGE_EXTS, config.MAX_IMAGE_BYTES, "image")
        _check_image(p)
        res = _run("ALIGN", registry.ALIGN.predict, text, p)
        report = build_report(text, ["text", "image"] if text else ["image"],
                              {"text_image": {"status": "analyzed", "result": res}})
        return {"ok": True, "result": res, "report": report}
    finally:
        shutil.rmtree(work, ignore_errors=True)


@app.post("/api/analyze/video")
def analyze_video(video: Optional[UploadFile] = File(None)):
    if not _has_file(video):
        raise APIError(422, "video_required", "Upload a video file.")
    work = tempfile.mkdtemp(prefix="chem_app_")
    try:
        p = _spool(video, work, config.VIDEO_EXTS, config.MAX_VIDEO_BYTES, "video")
        res = _run("Video GAT", registry.VIDEO_GAT.predict, p)
        return {"ok": True, "result": res}
    finally:
        shutil.rmtree(work, ignore_errors=True)


@app.post("/api/analyze/audio")
def analyze_audio(audio: Optional[UploadFile] = File(None)):
    raise APIError(501, "audio_unavailable", registry.AUDIO_STATUS["reason"])


@app.post("/api/analyze/multimodal")
def analyze_multimodal(text: Optional[str] = Form(None), image: Optional[UploadFile] = File(None),
                       video: Optional[UploadFile] = File(None), audio: Optional[UploadFile] = File(None)):
    text = _clean_text(text)
    has_img, has_vid, has_aud = _has_file(image), _has_file(video), _has_file(audio)
    if not (text or has_img or has_vid or has_aud):
        raise APIError(400, "no_input", "Provide at least one of: text, image, video.")
    t0 = time.time()
    work = tempfile.mkdtemp(prefix="chem_app_")
    results: Dict[str, Dict[str, Any]] = {}
    submitted: List[str] = [m for m, on in (("text", bool(text)), ("image", has_img), ("video", has_vid),
                                              ("audio", has_aud)) if on]
    try:
        # Validate every upload before running any model.
        img_path = vid_path = None
        if has_img:
            img_path = _spool(image, work, config.IMAGE_EXTS, config.MAX_IMAGE_BYTES, "image")
            _check_image(img_path)
        if has_vid:
            vid_path = _spool(video, work, config.VIDEO_EXTS, config.MAX_VIDEO_BYTES, "video")

        # Text + image -> ALIGN
        if img_path:
            try:
                results["text_image"] = {"status": "analyzed", "inputs": ["text", "image"] if text else ["image"],
                                         "result": _run("ALIGN", registry.ALIGN.predict, text, img_path)}
            except APIError as e:
                results["text_image"] = {"status": "error", "inputs": ["image"], "error": {"code": e.code,
                                                                                           "message": e.message}}
        elif text:
            results["text_image"] = {"status": "not_analyzed", "inputs": ["text"],
                                     "reason": "ALIGN did not run: it analyses text together with an image."}
        # Video -> Video GAT
        if vid_path:
            try:
                results["video"] = {"status": "analyzed", "inputs": ["video"],
                                    "result": _run("Video GAT", registry.VIDEO_GAT.predict, vid_path)}
            except APIError as e:
                results["video"] = {"status": "error", "inputs": ["video"], "error": {"code": e.code,
                                                                                      "message": e.message}}
        if has_aud:
            results["audio"] = {"status": "unavailable", "inputs": ["audio"], "reason": registry.AUDIO_STATUS["reason"]}

        # Video and/or text-only -> OCR (conditional) + unified text model -> Fusion V2 (added 2026-12-09)
        fusion = None
        if config.VIDEO_TEXT_FUSION_ENABLED and (vid_path or (text and not img_path and config.TEXT_ONLY_USES_TEXT_MODEL)):
            fusion, results["text"] = _video_text_fusion(text, vid_path, img_path, results.get("video"), work)

        report = build_report(text, submitted, results)  # single source of truth for the dashboard
        if fusion is not None:
            report["fusion"] = fusion
            report["review_score"] = compute_review_score(fusion, results.get("text"))
            report["display"] = build_fusion_display(fusion, results, submitted, text, report["review_score"])
            report["verdict"] = fusion["outcome"]
            report["policy_status"] = f"RISK: {fusion['risk_level']}"
            report["triggered_by"] = fusion["contributing_modalities"]
            report["decision_logic"] = ("Fusion V2 (provisional, not validated): Video GAT anomaly + text-model "
                                        "categories combined by a fixed decision table; scores never averaged.")
            report["categories_supported"] = bool(fusion["modalities"]["text"]["available"])
        return {"ok": True, "submitted": submitted, "results": results, "report": report,
                "overall": {"verdict": report["verdict"], "policy_status": report["policy_status"],
                            "flagged_by": report["triggered_by"],
                            "models_run": [v["result"]["model"] for v in results.values() if v.get("status") == "analyzed"],
                            "rule": report["decision_logic"]},
                "categories_supported": bool(report.get("categories_supported")),
                "categories_note": ("Categories come from the unified text model only (Video GAT and ALIGN output "
                                    "no categories)." if report.get("categories_supported") else
                                    "None of the models that ran outputs policy categories."),
                "total_seconds": round(time.time() - t0, 2)}
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ---------------------------------------------------------------------------- frontend
_ASSETS = os.path.join(config.FRONTEND_DIR, "assets")
if os.path.isdir(_ASSETS):
    app.mount("/assets", StaticFiles(directory=_ASSETS), name="assets")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(os.path.join(config.FRONTEND_DIR, "index.html"))
