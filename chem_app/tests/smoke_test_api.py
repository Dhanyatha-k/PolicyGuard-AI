"""
CHEM web app smoke test. Uses VALIDATION data only (never test_seen / test_unseen). No training.

    # backend must be running on 127.0.0.1:8000
    .venv\\Scripts\\python.exe -m chem_app.tests.smoke_test_api --video <path to a video>

Checks: health, model status, ALIGN, Video GAT, audio (expects 501), text+image, text+image+video,
invalid files, missing-checkpoint handling (in-process, with a patched path; real files untouched),
and that the frontend page and assets are served.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time

import requests

from chem_eval.protocol import load_split

BASE = "http://127.0.0.1:8000"
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {detail}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    a = ap.parse_args()

    meme = next(r for r in load_split("val") if r["has_image"] and r["label"] == 1)
    img_bytes = open(meme["img"], "rb").read()

    r = requests.get(f"{BASE}/api/health"); check("1 health", r.ok and r.json()["ok"])
    r = requests.get(f"{BASE}/api/models/status"); s = r.json()["models"]
    check("2 model status", s["text_image"]["available"] and s["video"]["available"] and not s["audio"]["available"],
          json.dumps({k: (v.get("available"), v.get("loaded")) for k, v in s.items() if isinstance(v, dict) and "available" in v}))

    t0 = time.time()
    r = requests.post(f"{BASE}/api/analyze/text-image", data={"text": meme["text"]},
                      files={"image": ("meme.png", img_bytes, "image/png")})
    j = r.json()
    check("3 ALIGN inference", r.ok and j["result"]["model"] == "ALIGN" and len(j["result"]["seed_probabilities"]) == 3,
          f"val id {meme['id']} label=1 -> {j.get('result', {}).get('prediction')} p={j.get('result', {}).get('harmful_probability')} ({time.time() - t0:.1f}s)")

    t0 = time.time()
    with open(a.video, "rb") as f:
        r = requests.post(f"{BASE}/api/analyze/video", files={"video": ("clip.avi", f, "video/x-msvideo")})
    j = r.json()
    check("4 Video GAT inference", r.ok and j["result"]["model"] == "Video GAT",
          f"-> {j.get('result', {}).get('prediction')} p={j.get('result', {}).get('harmful_probability')} ({time.time() - t0:.1f}s)")

    r = requests.post(f"{BASE}/api/analyze/audio", files={"audio": ("a.wav", b"RIFF0000", "audio/wav")})
    check("5 audio marked unavailable", r.status_code == 501, r.json()["error"]["code"])

    r = requests.post(f"{BASE}/api/analyze/multimodal", data={"text": meme["text"]},
                      files={"image": ("meme.png", img_bytes, "image/png")})
    j = r.json()
    check("6 text+image multimodal", r.ok and j["results"]["text_image"]["status"] == "analyzed" and "video" not in j["results"],
          f"overall={j['overall']['verdict']}")

    with open(a.video, "rb") as f:
        r = requests.post(f"{BASE}/api/analyze/multimodal", data={"text": meme["text"]},
                          files={"image": ("meme.png", img_bytes, "image/png"), "video": ("clip.avi", f, "video/x-msvideo")})
    j = r.json()
    check("7 text+image+video multimodal", r.ok and j["results"]["text_image"]["status"] == "analyzed"
          and j["results"]["video"]["status"] == "analyzed",
          f"overall={j['overall']['verdict']} flagged_by={j['overall']['flagged_by']} ({j['total_seconds']}s)")

    bad = [
        ("8a image wrong type", "text-image", {"image": ("notes.txt", b"hello", "text/plain")}, 415),
        ("8b corrupt image", "text-image", {"image": ("broken.png", b"\x89PNG not really", "image/png")}, 415),
        ("8c empty image", "text-image", {"image": ("empty.png", b"", "image/png")}, 400),
        ("8d video wrong type", "video", {"video": ("x.exe", b"MZ....", "application/octet-stream")}, 415),
        ("8e corrupt video", "video", {"video": ("broken.mp4", b"\x00" * 2048, "video/mp4")}, 422),
        ("8f text-only to text-image", "text-image", None, 422),
    ]
    for name, ep, files, code in bad:
        r = requests.post(f"{BASE}/api/analyze/{ep}", data={"text": "hello"}, files=files)
        check(name, r.status_code == code and not r.json()["ok"], f"HTTP {r.status_code} {r.json()['error']['code']}")
    r = requests.post(f"{BASE}/api/analyze/multimodal", data={})
    check("8g empty multimodal", r.status_code == 400, f"HTTP {r.status_code}")
    r = requests.post(f"{BASE}/api/analyze/multimodal", data={"text": "x" * 2001})
    check("8h text too long", r.status_code == 400, f"HTTP {r.status_code}")
    r = requests.post(f"{BASE}/api/analyze/multimodal", data={"text": "only text"})
    j = r.json()
    # Updated 2026-12-09: text-only now gets a system decision from the text policy rule (lowercase -> SAFE);
    # ALIGN still does not run and no model score is produced.
    from chem_app import config as _cfg
    if _cfg.TEXT_POLICY_RULE_ENABLED:
        check("8i text only -> ALIGN not run, no model score; rule decides", r.ok
              and j["results"]["text_image"]["status"] == "not_analyzed" and "result" not in j["results"]["text_image"]
              and j["overall"]["verdict"] == "SAFE" and j["report"]["components"]["text_image"]["decided_by"] == "text_policy_rule")
    else:  # rule on hold: text alone has no model, so nothing is decided
        check("8i text only -> not analysed (no fake score)", r.ok
              and j["results"]["text_image"]["status"] == "not_analyzed" and j["overall"]["verdict"] == "NOT_ANALYZED")

    # 9: missing checkpoint, in-process with a patched path (real checkpoint files are not touched).
    from fastapi.testclient import TestClient
    from chem_app import config
    from chem_app.api import main as api
    from chem_app.inference.align_inference import AlignModel
    from chem_app.inference import registry
    orig_ckpts, orig_align = list(config.ALIGN_CHECKPOINTS), registry.ALIGN
    try:
        config.ALIGN_CHECKPOINTS[:] = [p.replace("seed42", "seed_DOES_NOT_EXIST") for p in orig_ckpts]
        registry.ALIGN = AlignModel()
        c = TestClient(api.app)
        st = c.get("/api/models/status").json()["models"]["text_image"]
        r = c.post("/api/analyze/text-image", data={"text": "x"}, files={"image": ("m.png", img_bytes, "image/png")})
        check("9 missing checkpoint handled", (not st["available"]) and r.status_code == 503,
              f"status.available={st['available']} HTTP {r.status_code} {r.json()['error']['message'][:80]}")
    finally:
        config.ALIGN_CHECKPOINTS[:] = orig_ckpts
        registry.ALIGN = orig_align

    r1 = requests.get(f"{BASE}/"); r2 = requests.get(f"{BASE}/assets/app.js"); r3 = requests.get(f"{BASE}/assets/app.css")
    pre = requests.options(f"{BASE}/api/analyze/multimodal", headers={"Origin": "http://localhost:5500",
                                                                      "Access-Control-Request-Method": "POST"})
    check("10 frontend served + CORS", r1.ok and "Multimodal Policy Analyzer" in r1.text and r2.ok and r3.ok
          and pre.headers.get("access-control-allow-origin") == "http://localhost:5500")

    n_fail = sum(1 for _, ok in results if not ok)
    print(f"\n{len(results) - n_fail}/{len(results)} checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
