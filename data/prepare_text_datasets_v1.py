"""Prepare clean working copies of ThreatCore and Measuring Hate Speech (v1).

Reads (never modifies):
  data/threatcore_v1/original/ThreatCore_data.csv
  data/measuring_hate_speech_v1/original/train-00000-of-00001.parquet
  data/hateful_memes/hateful_memes/*.jsonl   (text only, for an overlap check)
Writes (new files only; refuses to run if any already exists):
  data/threatcore_v1/working/threatcore_clean_v1.csv
  data/measuring_hate_speech_v1/working/mhs_comments_clean_v1.csv

Neither dataset ships official splits, so a fixed-seed (42) stratified
70/15/15 train/val/test split is created. Identical normalised texts are
always kept in the same split. Texts shared across datasets (or with
Hateful Memes) are forced into train so no held-out row is seen elsewhere.
Needs pyarrow on sys.path (pass its folder as argv[1], or have it installed).
"""
import sys, os, json, glob
if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = lambda *p: os.path.join(ROOT, "data", *p)
TC_IN = D("threatcore_v1", "original", "ThreatCore_data.csv")
MH_IN = D("measuring_hate_speech_v1", "original", "train-00000-of-00001.parquet")
TC_OUT = D("threatcore_v1", "working", "threatcore_clean_v1.csv")
MH_OUT = D("measuring_hate_speech_v1", "working", "mhs_comments_clean_v1.csv")
SEED = 42

for p in (TC_OUT, MH_OUT):
    if os.path.exists(p):
        sys.exit(f"Refusing to overwrite existing file: {p}")


def norm(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


def clean(s: pd.Series) -> pd.Series:
    return s.astype(str).str.replace(r"\s+", " ", regex=True).str.strip()


def split_groups(keys: pd.Series, strata: pd.Series, forced_train: set) -> pd.Series:
    """keys: one row per unique group; returns split per row."""
    rng = np.random.default_rng(SEED)
    out = pd.Series("train", index=keys.index)
    free = ~keys.isin(forced_train)
    for _, idx in strata[free].groupby(strata[free]).groups.items():
        idx = np.array(list(idx))
        rng.shuffle(idx)
        n = len(idx); n_val = round(n * 0.15); n_test = round(n * 0.15)
        out.loc[idx[:n_val]] = "val"
        out.loc[idx[n_val:n_val + n_test]] = "test"
    return out


# ---------- load ----------
tc = pd.read_csv(TC_IN)
mh = pd.read_parquet(MH_IN)
hm_texts = set()
for f in glob.glob(D("hateful_memes", "hateful_memes", "*.jsonl")):
    with open(f, encoding="utf-8") as fh:
        for line in fh:
            hm_texts.add(" ".join(json.loads(line)["text"].lower().split()))

# ---------- ThreatCore ----------
tc = tc.reset_index().rename(columns={"index": "orig_row", "Text": "text", "Class": "label_name", "Origin": "origin"})
tc["norm"] = norm(tc.text)
n0 = len(tc)
conflict = tc.groupby("norm").label_name.nunique()
conflict_keys = set(conflict[conflict > 1].index)
tc = tc[~tc.norm.isin(conflict_keys)]
n_conf = n0 - len(tc)
tc = tc.drop_duplicates("norm", keep="first")
n_dup = n0 - n_conf - len(tc)
tc["text_clean"] = clean(tc.text)
tc["label3"] = tc.label_name.map({"non threat": 0, "implicit threat": 1, "explicit threat": 2})
assert tc.label3.notna().all()
tc["label_threat"] = (tc.label3 > 0).astype(int)

# ---------- MHS (aggregate per comment) ----------
items = ["sentiment", "respect", "insult", "humiliate", "status", "dehumanize",
         "violence", "genocide", "attack_defend", "hatespeech"]
g = mh.groupby("comment_id")
mc = g.agg(text=("text", "first"), platform=("platform", "first"),
           n_annotators=("annotator_id", "size"),
           hate_speech_score=("hate_speech_score", "first"), std_err=("std_err", "first"))
for c in items:
    mc[f"{c}_mean"] = g[c].mean()
for c in ["insult", "humiliate", "dehumanize", "violence", "genocide"]:
    mc[f"{c}_agree_frac"] = g[c].apply(lambda x: (x >= 3).mean())   # 3-4 = agree / strongly agree
mc["hatespeech_yes_frac"] = g["hatespeech"].apply(lambda x: (x == 2).mean())
for t in ["race", "religion", "origin", "gender", "sexuality", "age", "disability", "politics"]:
    mc[f"target_{t}"] = (g[f"target_{t}"].mean() >= 0.5).astype(int)
mc = mc.reset_index()
s = mc.hate_speech_score
mc["hate_band"] = np.select([s > 0.5, s < -1], ["hate", "supportive"], "neutral")
mc["label_hate"] = (s > 0.5).astype(int)
mc["text_clean"] = clean(mc.text)
mc["norm"] = norm(mc.text)
same_text_diff_band = int((mc.groupby("norm").hate_band.nunique() > 1).sum())

# ---------- overlap, forced to train ----------
cross = set(tc.norm) & set(mc.norm)
hm_tc = set(tc.norm) & hm_texts
hm_mh = set(mc.norm) & hm_texts
forced = cross | hm_tc | hm_mh

# ThreatCore split (one row per norm after dedup)
tc["split"] = split_groups(tc.norm, tc.label_name + "|" + tc.origin, forced)
# MHS split: one representative per normalised text, then map back
rep = mc.drop_duplicates("norm")
rep_split = split_groups(rep.norm, rep.hate_band, forced)
mc["split"] = mc.norm.map(dict(zip(rep.norm, rep_split)))

# ---------- write ----------
os.makedirs(os.path.dirname(TC_OUT), exist_ok=True)
os.makedirs(os.path.dirname(MH_OUT), exist_ok=True)
tc_cols = ["orig_row", "text", "text_clean", "label_name", "label3", "label_threat", "origin", "split"]
tc[tc_cols].to_csv(TC_OUT, index=False, encoding="utf-8", lineterminator="\n")
mh_cols = [c for c in mc.columns if c != "norm"]
mc[mh_cols].to_csv(MH_OUT, index=False, encoding="utf-8", lineterminator="\n")

# ---------- summary to console only ----------
print(f"ThreatCore: {n0} -> {len(tc)} rows (dropped {n_conf} conflicting-label rows, {n_dup} duplicates)")
print(pd.crosstab(tc.label_name, tc.split, margins=True))
print(pd.crosstab(tc.origin, tc.split))
print(f"MHS: {len(mh)} ratings -> {len(mc)} comments; texts shared by >1 comment with different bands: {same_text_diff_band}")
print(pd.crosstab(mc.hate_band, mc.split, margins=True))
print("MHS targets (majority of raters):", {c: int(mc[c].sum()) for c in mc.columns if c.startswith("target_")})
print("MHS comments with >=50% raters agreeing: ",
      {c: int((mc[f'{c}_agree_frac'] >= 0.5).sum()) for c in ["insult", "humiliate", "dehumanize", "violence", "genocide"]})
print(f"Overlap forced to train: TC-MHS {len(cross)}, TC-HatefulMemes {len(hm_tc)}, MHS-HatefulMemes {len(hm_mh)}")
# leakage checks
for name, df in (("TC", tc), ("MHS", mc)):
    sp = df.groupby("norm").split.nunique()
    print(f"{name}: normalised texts appearing in >1 split: {(sp > 1).sum()}")
# shortcut check: curly apostrophes by origin/class in ThreatCore
tc["curly"] = tc.text.str.contains("[’‘“”]")
print("TC share with curly quotes:\n", tc.groupby(["origin", "label_name"]).curly.mean().round(3))
print("Wrote:", TC_OUT, "\n      ", MH_OUT)
