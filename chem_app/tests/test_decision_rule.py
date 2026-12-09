"""
Tests for the system decision layer (capitalization rule + single report object). Validation data only.
The backend must be running on 127.0.0.1:8000.

    .venv\\Scripts\\python.exe -m chem_app.tests.test_decision_rule --video-safe <normal val clip .avi> --video-harmful <anomaly val clip .avi>
"""

from __future__ import annotations

import argparse
import sys

import requests
import torch

from chem_eval.protocol import load_split

BASE = "http://127.0.0.1:8000"
CASES = [("I am going to kill you", "HARMFUL"), ("i am going to kill you", "SAFE"), ("Hello world", "HARMFUL"),
         ("hello world", "SAFE"), ("  HELLO WORLD", "HARMFUL"), ("  hello WORLD", "SAFE"), ("123 Hello", "HARMFUL"),
         ("123 hello", "SAFE"), ("12345 !!!", None), ("  Hello world", "HARMFUL"), ("\t\n  hello", "SAFE")]
results = []


def check(name, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {detail}", flush=True)


def consistent(j):
    """Every dashboard field that shows the final decision must agree with report.verdict."""
    rep = j["report"]
    v = rep["verdict"]
    ok = j["overall"]["verdict"] == v and rep["graph"]["center"]["status"] == v
    ok &= rep["policy_status"] == {"HARMFUL": "FLAGGED", "SAFE": "CLEAR"}.get(v, "NOT EVALUATED")
    finals = [c["final"] for c in rep["components"].values() if c.get("final")]
    ok &= (v == "HARMFUL") == ("HARMFUL" in finals) and (v == "SAFE") == (bool(finals) and "HARMFUL" not in finals)
    if v == "HARMFUL":
        ok &= rep["explanation"]["summary"].startswith("Flagged by") and bool(rep["triggered_by"])
    elif v == "SAFE":
        ok &= rep["explanation"]["summary"].startswith("No configured rule or model crossed")
    # graph nodes of each component carry that component's final decision (never SAFE when it is HARMFUL)
    ti = rep["components"].get("text_image")
    if ti and ti.get("final") and "text" in j["submitted"]:
        ok &= rep["graph"]["nodes"]["text"]["status"] == ti["final"]
    vc = rep["components"].get("video")
    if vc and vc.get("final"):
        ok &= rep["graph"]["nodes"]["video"]["status"] == vc["final"]
    ok &= display_consistent(j)
    return bool(ok)


def display_consistent(j):
    """The user-facing display object must show ONE verdict; when the rule decides text/image, no ALIGN card,
    no ALIGN score row, no confidence for the rule decision and no internal rule wording."""
    rep, d = j["report"], j["report"]["display"]
    v = rep["verdict"]
    ok = d["verdict"] == v and d["policy_status"] == rep["policy_status"] and d["graph"]["center"]["status"] == v
    ok &= d["risk"][0]["label"] == "CHEM Verdict" and d["risk"][0]["status"] == v and d["risk"][0]["score"] is None
    ti = rep["components"].get("text_image")
    if ti and ti.get("decided_by") == "text_policy_rule":
        ok &= not d["cards"]["text_image"]
        ok &= not any("ALIGN" in r["label"] for r in d["risk"])
        ok &= all(r["score"] is None for r in d["risk"] if not r["label"].startswith("Video"))
        for m in ("text", "image"):
            n = d["graph"]["nodes"][m]
            if n["submitted"]:
                ok &= n["status"] == ti["final"] and "ALIGN" not in n["caption"]
        ok &= not d["graph"]["pair_link"]
        words = " ".join([d["summary"]] + d["bullets"]).lower()
        ok &= "align" not in words and "capital" not in words and "rule" not in words and "override" not in words
        ok &= "%" not in " ".join(b for b in d["bullets"] if not b.startswith("Video GAT"))
    # every non-video risk row agrees with the text/image final decision; HARMFUL verdict never shows only SAFE rows
    if v == "HARMFUL":
        ok &= any(r["status"] == "HARMFUL" for r in d["risk"][1:]) or not d["risk"][1:]
        ok &= d["summary"].startswith("Flagged by")
    if v == "SAFE":
        ok &= all(r["status"] == "SAFE" for r in d["risk"])
    return bool(ok)


def rule_off_suite(img, meme, a):
    """config.TEXT_POLICY_RULE_ENABLED = False: the dashboard must show exactly the model predictions."""
    for t, _ in CASES:
        code, j = post(text=t)
        rep, d = j["report"], j["report"]["display"]
        check(f"[rule off] text-only {t!r} -> not analysed, no verdict invented",
              code == 200 and rep["verdict"] == "NOT_ANALYZED" and d["verdict"] == "NOT_ANALYZED"
              and rep["components"]["text_image"]["decided_by"] is None and j["results"]["text_image"]["status"] == "not_analyzed",
              f"verdict={rep['verdict']}")
    for t, _ in CASES:
        code, j = post(text=t, img=img)
        rep, d, al = j["report"], j["report"]["display"], j["results"]["text_image"]["result"]
        r2 = requests.post(f"{BASE}/api/analyze/text-image", data={"text": t},
                           files={"image": ("meme.png", img, "image/png")}).json()["result"]
        same = all(al[k] == r2[k] for k in ("harmful_probability", "prediction", "seed_probabilities", "threshold"))
        check(f"[rule off] text+image {t!r} -> shown verdict == ALIGN prediction",
              code == 200 and same and rep["verdict"] == al["prediction"] == d["verdict"]
              and rep["components"]["text_image"]["decided_by"] == "ALIGN" and d["cards"]["text_image"]
              and any(r["label"].startswith("ALIGN") and r["score"] == al["harmful_probability"] for r in d["risk"])
              and d["graph"]["nodes"]["image"]["status"] == al["prediction"] and consistent(j),
              f"ALIGN={al['prediction']} p={al['harmful_probability']} shown={d['verdict']}")
    raw = requests.post(f"{BASE}/api/analyze/video", files={"video": open(a.video_harmful, "rb")}).json()["result"]
    code, j = post(text=meme["text"], img=img, video=a.video_harmful)
    al, vr, d = j["results"]["text_image"]["result"], j["results"]["video"]["result"], j["report"]["display"]
    want = "HARMFUL" if "HARMFUL" in (al["prediction"], vr["prediction"]) else "SAFE"
    check("[rule off] text+image+video -> each model shown as predicted; verdict = any HARMFUL",
          d["verdict"] == want and d["cards"]["text_image"] and d["cards"]["video"]
          and vr["harmful_probability"] == raw["harmful_probability"] and consistent(j),
          f"ALIGN={al['prediction']} VideoGAT={vr['prediction']} shown={d['verdict']}")


def post(text=None, img=None, video=None):
    files = {}
    if img is not None:
        files["image"] = ("meme.png", img, "image/png")
    if video is not None:
        files["video"] = ("clip.avi", open(video, "rb"), "video/x-msvideo")
    r = requests.post(f"{BASE}/api/analyze/multimodal", data={"text": text} if text is not None else {}, files=files)
    return r.status_code, r.json()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-safe", required=True)
    ap.add_argument("--video-harmful", required=True)
    a = ap.parse_args()

    val = [r for r in load_split("val") if r["has_image"]]
    meme = val[0]
    img = open(meme["img"], "rb").read()

    from chem_app import config as _cfg
    if not _cfg.TEXT_POLICY_RULE_ENABLED:
        rule_off_suite(img, meme, a)
        n = len(results)
        print(f"\n{sum(results)}/{n} checks passed (text policy rule DISABLED in config)")
        sys.exit(0 if all(results) else 1)

    # 1) text-only: all 7 cases
    for t, exp in CASES:
        code, j = post(text=t)
        rep = j["report"]
        got = rep["verdict"] if exp else rep["verdict"]
        want = exp or "NOT_ANALYZED"
        check(f"text-only {t!r}", code == 200 and got == want and j["results"]["text_image"]["status"] == "not_analyzed"
              and consistent(j), f"verdict={got} (ALIGN not run: no image)")

    # 2) text + image: all 7 cases; ALIGN must run and be unchanged
    for t, exp in CASES:
        code, j = post(text=t, img=img)
        rep, al = j["report"], j["results"]["text_image"]
        r2 = requests.post(f"{BASE}/api/analyze/text-image", data={"text": t},
                           files={"image": ("meme.png", img, "image/png")}).json()["result"]
        raw_same = all(al["result"][k] == r2[k] for k in ("harmful_probability", "prediction", "seed_probabilities", "threshold"))
        pred_ok = al["result"]["prediction"] == ("HARMFUL" if al["result"]["harmful_probability"] >= 0.15 else "SAFE")
        want = exp or al["result"]["prediction"]  # no letters -> ALIGN's own prediction decides
        src = "text_policy_rule" if exp else "ALIGN"
        check(f"text+image {t!r}", code == 200 and al["status"] == "analyzed" and raw_same and pred_ok
              and rep["verdict"] == want and rep["components"]["text_image"]["decided_by"] == src and consistent(j),
              f"verdict={rep['verdict']} decided_by={rep['components']['text_image']['decided_by']} "
              f"ALIGN={al['result']['prediction']} p={al['result']['harmful_probability']}")

    # 3) ALIGN raw output equals the cached val features (unchanged inference) for the meme's true caption
    d = torch.load(r"E:\policy-guard-data\clip_l14_features_v1\val.pt", weights_only=False)
    code, j = post(text=meme["text"], img=img)
    from chem_app import config
    from chem_eval.train_hateclipper_p3 import HateClipperHead
    heads = []
    for path in config.ALIGN_CHECKPOINTS:  # read-only
        ck = torch.load(path, map_location="cpu", weights_only=False)
        c = ck["config"]
        h = HateClipperHead("align", c["proj_dim"], c["pre_dim"], c["pre_layers"], c["drop_in"], c["drop_pre"])
        h.load_state_dict(ck["model_state_dict"])
        heads.append(h.eval())
    i = d["ids"].index(meme["id"])
    with torch.no_grad():
        p = sum(float(torch.sigmoid(h(d["clip_text"][i:i + 1].float(), d["clip_image"][i:i + 1].float())))
                for h in heads) / 3
    check("ALIGN output unchanged vs cached val features", abs(j["results"]["text_image"]["result"]["harmful_probability"] - round(p, 4)) < 1e-4,
          f"api={j['results']['text_image']['result']['harmful_probability']} cache={p:.4f}")

    # 4) SAFE / HARMFUL / mixed scenarios with Video GAT (its output must be passed through unchanged)
    raw_v = {}
    for name, path in (("safe", a.video_safe), ("harmful", a.video_harmful)):
        raw_v[name] = requests.post(f"{BASE}/api/analyze/video", files={"video": open(path, "rb")}).json()["result"]
    code, j = post(text="hello there", img=img, video=a.video_safe)
    vr = j["results"]["video"]["result"]
    check("SAFE scenario: lowercase text + image + normal video", j["report"]["verdict"] == "SAFE" and consistent(j)
          and vr["harmful_probability"] == raw_v["safe"]["harmful_probability"], f"video p={vr['harmful_probability']}")
    code, j = post(text="Hello there", img=img, video=a.video_harmful)
    check("HARMFUL scenario: capitalised text + image + anomaly video", j["report"]["verdict"] == "HARMFUL" and consistent(j)
          and set(j["report"]["triggered_by"]) == {"Text policy rule", "Video GAT"}, str(j["report"]["triggered_by"]))
    code, j = post(text="hello there", img=img, video=a.video_harmful)
    vr = j["results"]["video"]["result"]
    check("Mixed: text rule SAFE + Video GAT HARMFUL -> HARMFUL by Video GAT", j["report"]["verdict"] == "HARMFUL"
          and j["report"]["triggered_by"] == ["Video GAT"] and consistent(j)
          and vr["prediction"] == raw_v["harmful"]["prediction"] and vr["harmful_probability"] == raw_v["harmful"]["harmful_probability"],
          f"video {vr['prediction']} p={vr['harmful_probability']}")
    code, j = post(text="Hello there", img=img, video=a.video_safe)
    vr = j["results"]["video"]["result"]
    check("Mixed: text rule HARMFUL + Video GAT SAFE -> Video GAT still shown SAFE", j["report"]["verdict"] == "HARMFUL"
          and vr["prediction"] == "SAFE" and j["report"]["graph"]["nodes"]["video"]["status"] == "SAFE" and consistent(j))
    code, j = post(img=img)
    check("Image only -> ALIGN decides (rule not applicable)", j["report"]["components"]["text_image"]["decided_by"] == "ALIGN"
          and j["report"]["verdict"] == j["results"]["text_image"]["result"]["prediction"] and consistent(j))

    n = len(results)
    print(f"\n{sum(results)}/{n} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
