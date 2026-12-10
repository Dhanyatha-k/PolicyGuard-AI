"""Transcript-style and OCR/subtitle-style stress test for the unified text model (v2 heads).
stress_test_text_v2.py = stress_test_text_v1.py (kept unchanged) + per-seed key metrics.
Same transforms and RNG seeds, so the stressed texts are identical to v1's.

Evaluation only: the transformed texts are NEVER used for training or for choosing thresholds.
Thresholds are the ones chosen on the inner-dev set of the ORIGINAL text.

Reads (never modifies):
  the working CSVs (via train_unified_text_v2.load_table; dataset test splits are never loaded)
  E:/policy-guard-data/chem_text_unified_v1/features/<enc>/all.pt            (original val + dev features)
  E:/policy-guard-data/chem_text_unified_v1/checkpoints_v2/<variant>_seed*.pt
  local HF cache weights for the encoder (local_files_only)
Writes (new files only, skipped if they exist):
  E:/policy-guard-data/chem_text_unified_v1/features_stress_v1/<style>/<enc>/all.pt
Prints all metrics to the console.
"""
import os, sys, re, random, argparse, importlib.util
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("tu2", os.path.join(HERE, "train_unified_text_v2.py"))
tu2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(tu2)
BASE = tu2.BASE
ENC_NAMES = {"roberta_base": "roberta-base", "toxic_bert": "unitary/toxic-bert"}
FILLERS = ["uh", "um", "like", "you know", "i mean"]
OCR_CONF = {"o": "0", "O": "0", "l": "1", "I": "l", "i": "l", "e": "c", "a": "o", "s": "5", "S": "5",
            "B": "8", "g": "q", "t": "f", "h": "b", "n": "m", "u": "v"}


def sound_alike(w, rng):
    if len(w) < 3:
        return w
    k = rng.random()
    i = rng.randrange(1, len(w) - 1)
    if k < 0.4:                                   # drop a letter
        return w[:i] + w[i + 1:]
    if k < 0.7:                                   # vowel confusion
        vow = "aeiou"
        js = [j for j, ch in enumerate(w) if ch in vow]
        if js:
            j = rng.choice(js); return w[:j] + rng.choice(vow.replace(w[j], "")) + w[j + 1:]
        return w
    return w[:i] + w[i + 1] + w[i] + w[i + 2:] if i + 1 < len(w) else w   # transpose


def to_transcript(text, rng):
    t = re.sub(r"https?://\S+|www\.\S+", " ", text)
    t = re.sub(r"@\w+", " ", t).replace("#", " ")
    t = "".join(ch if ch.isascii() else " " for ch in t)          # emojis / symbols are not spoken
    t = t.lower()
    t = re.sub(r"(?<=\w)'(?=\w)", "\0", t)                        # protect in-word apostrophes
    t = re.sub(r"[^\w\s\0]", " ", t)
    t = t.replace("\0", "'" if rng.random() < 0.5 else "")
    out = []
    for w in t.split():
        r = rng.random()
        if r < 0.04:
            continue                                               # deleted word
        if r < 0.08:
            w = sound_alike(w, rng)                                # misheard word
        if rng.random() < 0.05:
            w = w.capitalize()                                     # inconsistent capitalisation
        out.append(w)
        if rng.random() < 0.02:
            out.append(rng.choice(FILLERS))
    words, j = [], 0
    while j < len(out):                                            # spacing errors: merged words
        if j + 1 < len(out) and rng.random() < 0.02:
            words.append(out[j] + out[j + 1]); j += 2
        else:
            words.append(out[j]); j += 1
    return " ".join(words) if words else "uh"


def to_ocr(text, rng):
    t = re.sub(r"\s+", " ", text).strip()
    if rng.random() < 0.5:
        t = t.upper()                                              # meme / subtitle caps
    chars = []
    for ch in t:
        if ch in ".,!?;:\"'()-" and rng.random() < 0.5:
            continue                                               # lost punctuation
        r = rng.random()
        if r < 0.01:
            continue                                               # dropped character
        if r < 0.04 and ch in OCR_CONF:
            ch = OCR_CONF[ch]                                      # glyph confusion
        chars.append(ch)
    words = "".join(chars).split()
    out, j = [], 0
    while j < len(words):
        w = words[j]
        if j + 1 < len(words) and rng.random() < 0.04:
            out.append(w + words[j + 1]); j += 2; continue         # merged words
        if len(w) > 4 and rng.random() < 0.03:
            k = rng.randrange(2, len(w) - 1); out.extend([w[:k], w[k:]]); j += 1; continue   # split word
        out.append(w); j += 1
    lines, line, n = [], [], rng.randint(5, 8)                     # subtitle-style line breaks
    for w in out:
        line.append(w)
        if len(line) >= n:
            lines.append(" ".join(line)); line, n = [], rng.randint(5, 8)
    if line:
        lines.append(" ".join(line))
    return "\n".join(lines) if lines else "-"


def embed_all(enc_key, texts, threads):
    torch.set_num_threads(threads)
    name = ENC_NAMES[enc_key]
    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    if enc_key == "toxic_bert":
        clf = AutoModelForSequenceClassification.from_pretrained(name, local_files_only=True).eval(); enc = clf.bert
    else:
        clf = None; enc = AutoModel.from_pretrained(name, local_files_only=True).eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    feats, logits = [None] * len(texts), [None] * len(texts)
    for s in range(0, len(order), 32):
        idx = order[s:s + 32]
        b = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            out = enc(**b); h = out.last_hidden_state; m = b["attention_mask"].unsqueeze(-1).float()
            mean = (h * m).sum(1) / m.sum(1)
            lg = clf.classifier(clf.dropout(out.pooler_output)) if clf is not None else None
        for j, i in enumerate(idx):
            feats[i] = mean[j]
            if lg is not None:
                logits[i] = lg[j]
        if s % 1600 == 0:
            print(f"    embedded {s}/{len(texts)}", flush=True)
    res = {"feats": torch.stack(feats)}
    if clf is not None:
        res["logits"] = torch.stack(logits)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", default="toxic_bert")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--show", type=int, default=2)
    a = ap.parse_args()
    encs = a.encoders.split(","); variant = "unified_mlp_v2_" + "+".join(encs)
    df = tu2.load_table()
    val = (df.split == "val").to_numpy(); dev = (df.part == "dev").to_numpy()
    tcm = (df.ds == "tc").to_numpy(); mhm = (df.ds == "mh").to_numpy()
    dv = df[val].reset_index(drop=True)
    ck_dir = os.path.join(BASE, "checkpoints_v2")
    models = [tu2.load_model(os.path.join(ck_dir, f)) for f in sorted(os.listdir(ck_dir)) if f.startswith(variant + "_seed")]
    print(f"{variant}: {len(models)} seed checkpoints")

    # thresholds: from inner-dev on ORIGINAL text, ensemble (same as the training report)
    Xdev = tu2.load_feats(df[dev & mhm], encs)
    pbd = np.mean([tu2.predict(m, (Xdev - mt["mu"]) / mt["sd"])[1].numpy() for m, mt in models], 0)
    ptd = np.mean([tu2.predict(m, (Xdev - mt["mu"]) / mt["sd"])[3].numpy() for m, mt in models], 0)
    th = tu2.pick_thresholds(pbd, ptd, df[dev & mhm])

    conds = {"original": None, "transcript": to_transcript, "ocr_subtitle": to_ocr}
    results = {}
    for cname, fn in conds.items():
        if fn is None:
            X = tu2.load_feats(dv, encs)
        else:
            rng = random.Random(1234 if cname == "transcript" else 5678)
            texts = [fn(t, rng) for t in dv.text.tolist()]
            if a.show:
                print(f"\n  examples ({cname}):")
                for t0, t1 in list(zip(dv.text, texts))[: a.show]:
                    print("    ORIG:", t0[:120].replace("\n", " "), "\n    NEW :", t1[:120].replace("\n", " / "))
            blocks = []
            for e in encs:
                fp = os.path.join(BASE, "features_stress_v1", cname, e, "all.pt")
                if os.path.exists(fp):
                    d = torch.load(fp)
                    assert d["uid"] == dv.uid.tolist()
                else:
                    print(f"  embedding {len(texts)} {cname} texts with {e} ...", flush=True)
                    d = embed_all(e, texts, a.threads); d["uid"] = dv.uid.tolist(); d["texts"] = texts
                    os.makedirs(os.path.dirname(fp), exist_ok=True); torch.save(d, fp)
                blocks.append(d["feats"].float())
                if "logits" in d:
                    blocks.append(d["logits"].float())
            X = torch.cat(blocks, 1)
        outs = [tu2.predict(m, (X - mt["mu"]) / mt["sd"]) for m, mt in models]
        # per-seed key metrics (each seed with its own inner-dev thresholds)
        vt_m0 = (dv.ds == "tc").to_numpy(); vm_m0 = (dv.ds == "mh").to_numpy()
        y3 = dv[vt_m0].threat3.to_numpy(); real0 = (dv[vt_m0].origin == "Dataset").to_numpy()
        tb0 = tu2.truth_bin(dv[vm_m0])
        for (m_, mt_), o in zip(models, outs):
            q3 = o[0].numpy()[vt_m0]; qb = o[1].numpy()[vm_m0]; tt = mt_["thresholds"]
            tm = tu2.threat_metrics(q3, y3); rm = tu2.threat_metrics(q3[real0], y3[real0])
            f = {c: tu2.f1_score(tb0[c], qb[:, tu2.BIN.index(c)] >= tt[c], zero_division=0) for c in ("hate", "insult", "violence")}
            print(f"  SEED {mt_['seed']} [{cname}] threat acc {tm['acc']:.3f}  threat AUROC {tm['auroc']:.3f}  "
                  f"hate F1 {f['hate']:.3f}  insult F1 {f['insult']:.3f}  violence F1 {f['violence']:.3f}  "
                  f"real implicit F1 {rm['F1'][1]:.3f}")
        p3 = np.mean([o[0].numpy() for o in outs], 0); pb = np.mean([o[1].numpy() for o in outs], 0)
        ps = np.mean([o[2].numpy() for o in outs], 0); pt = np.mean([o[3].numpy() for o in outs], 0)
        vt_m = (dv.ds == "tc").to_numpy(); vm_m = (dv.ds == "mh").to_numpy()
        vt = dv[vt_m]; vm = dv[vm_m]
        print(f"\n######## condition: {cname} ########")
        r = {"all": tu2.report_threat(p3[vt_m], vt.threat3.to_numpy(), f"{cname} ThreatCore val, all")}
        real = (vt.origin == "Dataset").to_numpy()
        r["real"] = tu2.report_threat(p3[vt_m][real], vt.threat3.to_numpy()[real], f"{cname} ThreatCore val, real text")
        r["mhs"] = tu2.report_mhs(pb[vm_m], ps[vm_m], pt[vm_m], vm, th, models[0][1]["score_mu"], models[0][1]["score_sd"])
        results[cname] = r

    print("\n######## SUMMARY: original vs transcript vs OCR/subtitle (validation, same thresholds) ########")
    hdr = f"{'metric':38s}" + "".join(f"{c:>14s}" for c in conds)
    print(hdr)
    def row(label, get):
        print(f"{label:38s}" + "".join(f"{get(results[c]):14.3f}" for c in conds))
    row("threat 3-class acc (all)", lambda r: r["all"]["acc"])
    row("threat macro-F1 (all)", lambda r: r["all"]["macro_f1"])
    row("threat macro-F1 (real text)", lambda r: r["real"]["macro_f1"])
    for k, n in enumerate(tu2.THREAT_NAMES):
        row(f"  F1 {n} (all)", lambda r, k=k: r["all"]["F1"][k])
        row(f"  F1 {n} (real)", lambda r, k=k: r["real"]["F1"][k])
    row("any-threat AUROC (all)", lambda r: r["all"]["bin_auroc"])
    for c in tu2.BIN:
        row(f"{c} F1", lambda r, c=c: r["mhs"][c]["F1"])
        row(f"{c} AUROC", lambda r, c=c: r["mhs"][c]["auroc"])
    for t in tu2.TGT:
        row(f"target {t} F1", lambda r, t=t: r["mhs"][f"tgt_{t}"]["F1"])
    row("gender_hate (derived) F1", lambda r: r["mhs"]["gender_hate"]["F1"])


if __name__ == "__main__":
    main()
