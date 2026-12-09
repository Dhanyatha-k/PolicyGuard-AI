"""Extract frozen sentence features for the unified text model (v1).

Reads (never modifies):
  data/threatcore_v1/working/threatcore_clean_v1.csv
  data/measuring_hate_speech_v1/working/mhs_comments_clean_v1.csv
  local HF cache weights: roberta-base, unitary/toxic-bert (no downloads: local_files_only)
Writes (new files only, under OUT_DIR; finished files are skipped, never overwritten):
  <OUT_DIR>/<encoder>/part_XXX.pt   (resumable chunks)
  <OUT_DIR>/<encoder>/all.pt        (dict: uid, feats [N, D], logits [N, 6] for toxic-bert)

Text fed to the encoders: text_clean with curly quotes made straight, so the
LLM-style typography in ThreatCore's generated rows is not a free shortcut.
Mean pooling over non-padding tokens, max 128 tokens.
"""
import os, sys, time, argparse
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TC = os.path.join(ROOT, "data", "threatcore_v1", "working", "threatcore_clean_v1.csv")
MH = os.path.join(ROOT, "data", "measuring_hate_speech_v1", "working", "mhs_comments_clean_v1.csv")
OUT_DIR = r"E:\policy-guard-data\chem_text_unified_v1\features"
ENCODERS = {"roberta_base": "roberta-base", "toxic_bert": "unitary/toxic-bert"}
QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2026": "..."})


def load_texts():
    tc = pd.read_csv(TC)
    mh = pd.read_csv(MH)
    a = pd.DataFrame({"uid": "tc_" + tc.orig_row.astype(str), "text": tc.text_clean})
    b = pd.DataFrame({"uid": "mh_" + mh.comment_id.astype(str), "text": mh.text_clean})
    df = pd.concat([a, b], ignore_index=True)
    df["text"] = df.text.astype(str).map(lambda s: s.translate(QUOTES))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=list(ENCODERS), required=True)
    ap.add_argument("--limit", type=int, default=0, help="benchmark on first N texts, writes nothing")
    ap.add_argument("--chunk", type=int, default=4000)
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 4)
    df = load_texts()
    name = ENCODERS[args.encoder]
    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    if args.encoder == "toxic_bert":
        clf = AutoModelForSequenceClassification.from_pretrained(name, local_files_only=True).eval()
        enc = clf.bert
    else:
        clf = None
        enc = AutoModel.from_pretrained(name, local_files_only=True).eval()

    def embed(texts):
        # sort by length within the chunk for less padding, then restore order
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        feats, logits = [None] * len(texts), [None] * len(texts)
        for s in range(0, len(order), 32):
            idx = order[s:s + 32]
            b = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=128, return_tensors="pt")
            with torch.no_grad():
                out = enc(**b)
                h = out.last_hidden_state
                m = b["attention_mask"].unsqueeze(-1).float()
                mean = (h * m).sum(1) / m.sum(1)
                lg = clf.classifier(clf.dropout(out.pooler_output)) if clf is not None else None
            for j, i in enumerate(idx):
                feats[i] = mean[j]
                if lg is not None:
                    logits[i] = lg[j]
        F = torch.stack(feats)
        L = torch.stack(logits) if clf is not None else None
        return F, L

    if args.limit:
        t = time.time(); embed(df.text.tolist()[: args.limit])
        dt = time.time() - t
        print(f"{args.encoder}: {args.limit} texts in {dt:.1f}s -> est. {dt / args.limit * len(df) / 60:.0f} min for {len(df)}")
        return

    out = os.path.join(OUT_DIR, args.encoder)
    final = os.path.join(out, "all.pt")
    if os.path.exists(final):
        sys.exit(f"Already exists, not overwriting: {final}")
    os.makedirs(out, exist_ok=True)
    texts = df.text.tolist()
    n_parts = (len(texts) + args.chunk - 1) // args.chunk
    t0 = time.time()
    for p in range(n_parts):
        f = os.path.join(out, f"part_{p:03d}.pt")
        if os.path.exists(f):
            continue
        F, L = embed(texts[p * args.chunk:(p + 1) * args.chunk])
        torch.save({"feats": F, "logits": L}, f)
        print(f"part {p + 1}/{n_parts} done, {(time.time() - t0) / 60:.1f} min", flush=True)
    parts = [torch.load(os.path.join(out, f"part_{p:03d}.pt")) for p in range(n_parts)]
    res = {"uid": df.uid.tolist(), "feats": torch.cat([x["feats"] for x in parts])}
    if parts[0]["logits"] is not None:
        res["logits"] = torch.cat([x["logits"] for x in parts])
        res["logit_names"] = [clf.config.id2label[i] for i in range(clf.config.num_labels)]
    torch.save(res, final)
    print("saved", final, tuple(res["feats"].shape))


if __name__ == "__main__":
    main()
