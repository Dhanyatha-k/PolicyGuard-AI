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
from chem_app.inference import registry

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
    for key, m in (("text_image", registry.ALIGN), ("video", registry.VIDEO_GAT)):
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

        report = build_report(text, submitted, results)  # single source of truth for the dashboard
        return {"ok": True, "submitted": submitted, "results": results, "report": report,
                "overall": {"verdict": report["verdict"], "policy_status": report["policy_status"],
                            "flagged_by": report["triggered_by"],
                            "models_run": [v["result"]["model"] for v in results.values() if v.get("status") == "analyzed"],
                            "rule": report["decision_logic"]},
                "categories_supported": False,
                "categories_note": "None of the connected models outputs policy categories, so no category "
                                   "risk scores are shown.",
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
