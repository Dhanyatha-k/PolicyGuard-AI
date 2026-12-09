"""
CHEM - READ-ONLY integrity check of the train/val data used for the Qwen2-VL LoRA run.

Works in two places with the same code:
  * on Kaggle (paste this whole file into ONE new notebook cell and run only that cell), using
    /kaggle/input/datasets/dhanyathakandukuri/chem-vlm-trainval  and
    /kaggle/input/datasets/parthplc/facebook-hateful-meme-dataset/data/img
  * on the laptop:  .venv\\Scripts\\python.exe chem_vlm\\verify_trainval_integrity.py
    using E:\\policy-guard-data\\vlm_kaggle_upload_v1 and E:\\policy-guard-data\\hateful_memes_kaggle\\data\\img

It only READS train.jsonl, val.jsonl, manifest.json, image_sha256_check.json and the images those two jsonl
files name. It never opens test.jsonl or any test image, never loads a model, never trains, and never
changes MODE or any dataset. Its only write is the report file (Kaggle: /kaggle/working/integrity_report.json;
laptop: no file, printed only).
"""
import glob
import hashlib
import json
import os
import re
from collections import Counter

from PIL import Image

ON_KAGGLE = os.path.isdir("/kaggle/input")
if ON_KAGGLE:
    DATA_DIR = "/kaggle/input/datasets/dhanyathakandukuri/chem-vlm-trainval"
    IMG_DIR = "/kaggle/input/datasets/parthplc/facebook-hateful-meme-dataset/data/img"
    REPORT = "/kaggle/working/integrity_report.json"
else:
    DATA_DIR = r"E:\policy-guard-data\vlm_kaggle_upload_v1"
    IMG_DIR = r"E:\policy-guard-data\hateful_memes_kaggle\data\img"
    REPORT = None

R = {"where": "kaggle" if ON_KAGGLE else "laptop", "data_dir": DATA_DIR, "img_dir": IMG_DIR, "checks": {}, "problems": []}


def check(name, ok, detail=""):
    R["checks"][name] = {"ok": bool(ok), "detail": detail}
    if not ok:
        R["problems"].append(f"{name}: {detail}")
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- 0. files in the private dataset
all_files = [p for p in glob.glob(os.path.join(DATA_DIR, "**", "*"), recursive=True) if os.path.isfile(p)]
names = [os.path.relpath(p, DATA_DIR).replace("\\", "/") for p in all_files]
check("0a no test-named file in private dataset", not [n for n in names if "test" in n.lower()],
      f"{len(names)} files")
manifest = json.load(open(os.path.join(DATA_DIR, "manifest.json"), encoding="utf-8"))
by_base = {os.path.basename(p): p for p in all_files}
mism = [k for k, h in manifest["files_sha256"].items()
        if os.path.basename(k) not in by_base or sha256(by_base[os.path.basename(k)]) != h]
check("0b every file matches manifest SHA-256 (uploaded intact)", not mism,
      f"{len(manifest['files_sha256']) - len(mism)}/{len(manifest['files_sha256'])} match" + (f"; bad {mism[:5]}" if mism else ""))

# ---------------------------------------------------------------- 1. records, labels, ids
rows = {}
for split in ("train", "val"):
    with open(os.path.join(DATA_DIR, f"{split}.jsonl"), encoding="utf-8") as f:
        rows[split] = [json.loads(l) for l in f if l.strip()]
tr, va = rows["train"], rows["val"]
check("1a record counts", len(tr) == 8500 and len(va) == 614, f"train {len(tr)}, val {len(va)}")
keys_ok = all(set(r) == {"id", "img_file", "text", "label", "source"} for r in tr + va)
check("1b every record has exactly id, img_file, text, label, source", keys_ok)
bad_lab = [r["id"] for r in tr + va if r["label"] not in (0, 1) or isinstance(r["label"], bool)]
check("1c labels are 0/1 integers", not bad_lab, f"bad {bad_lab[:5]}" if bad_lab else "")
lt, lv = Counter(r["label"] for r in tr), Counter(r["label"] for r in va)
check("1d label counts match manifest", {str(k): v for k, v in lt.items()} == {str(k): v for k, v in manifest["train"]["labels"].items()}
      and {str(k): v for k, v in lv.items()} == {str(k): v for k, v in manifest["val"]["labels"].items()},
      f"train {dict(lt)}, val {dict(lv)}")
src_t, src_v = Counter(r["source"] for r in tr), Counter(r["source"] for r in va)
check("1e sources: train all 'train'; val = 500 dev_seen + 114 dev_unseen", src_t == {"train": 8500}
      and src_v == {"dev_seen": 500, "dev_unseen": 114}, f"train {dict(src_t)}, val {dict(src_v)}")
empty = [r["id"] for r in tr + va if not isinstance(r["text"], str) or not r["text"].strip()]
check("1f no empty meme text", not empty, f"{len(empty)} empty" if empty else "")
for split, rs in rows.items():
    d = [k for k, c in Counter(r["id"] for r in rs).items() if c > 1]
    di = [k for k, c in Counter(r["img_file"] for r in rs).items() if c > 1]
    check(f"1g no duplicate ids / image files within {split}", not d and not di,
          f"dup ids {d[:5]}, dup img {di[:5]}" if d or di else "")
ov = {r["id"] for r in tr} & {r["id"] for r in va}
ovi = {r["img_file"] for r in tr} & {r["img_file"] for r in va}
check("1h no train/val overlap (ids and image files)", not ov and not ovi, f"{len(ov)} ids, {len(ovi)} images" if ov or ovi else "")
badname = [r["id"] for r in tr + va if not re.fullmatch(r"\d{5}\.png", r["img_file"]) or int(r["img_file"][:5]) != int(r["id"])]
check("1i image file name matches id (e.g. id 8291 -> 08291.png)", not badname, f"bad {badname[:5]}" if badname else "")
check("1j the 26 no-image val memes are excluded", len(manifest["val"]["excluded_no_image_ids"]) == 26
      and not set(manifest["val"]["excluded_no_image_ids"]) & {r["id"] for r in va})

# ---------------------------------------------------------------- 2. image resolution (missing)
extra = {os.path.basename(p): p for p in all_files if p.lower().endswith(".png")}
public = set(os.listdir(IMG_DIR))
missing, where, both = {}, Counter(), []
for split, rs in rows.items():
    for r in rs:
        in_pub, in_ext = r["img_file"] in public, r["img_file"] in extra
        if in_pub and in_ext:
            both.append(r["img_file"])
        if in_pub:
            r["path"] = os.path.join(IMG_DIR, r["img_file"]); where[f"{split}:public"] += 1
        elif in_ext:
            r["path"] = extra[r["img_file"]]; where[f"{split}:extra"] += 1
        else:
            missing.setdefault(split, []).append(r["id"])
check("2a MISSING images: every record's image resolves", not missing,
      f"resolved {dict(where)}" + (f"; missing {{k: len(v)}} {missing}" if missing else ""))
extra_used = {r["img_file"] for r in va if r.get("path", "").startswith(DATA_DIR)}
check("2b the 114 extra images are all used, only by val dev_unseen, and not duplicated in the public copy",
      len(extra) == 114 and extra_used == set(extra) and not both
      and all(r["source"] == "dev_unseen" for r in va if r["img_file"] in extra),
      f"extra files {len(extra)}, used {len(extra_used)}, also-in-public {len(both)}")

# ---------------------------------------------------------------- 3. image decoding (corrupted)
corrupt, modes, sizes, hashes = [], Counter(), [], {}
for r in tr + va:
    if "path" not in r:
        continue
    try:
        with Image.open(r["path"]) as im:
            im.verify()                                  # structural check
        with Image.open(r["path"]) as im:
            im.load()                                    # full decode
            modes[im.mode] += 1
            w, h = im.size
            assert w >= 16 and h >= 16, f"tiny image {w}x{h}"
            im.convert("RGB")                            # the exact conversion the training script does
            sizes.append(w * h)
        hashes.setdefault(hashlib.md5(open(r["path"], "rb").read()).hexdigest(), []).append(r["id"])
    except Exception as e:                               # noqa: BLE001
        corrupt.append((r["id"], f"{type(e).__name__}: {e}"[:120]))
check("3a CORRUPTED images: every image opens, fully decodes and converts to RGB", not corrupt,
      f"{len(sizes)} decoded; modes {dict(modes)}; pixels min {min(sizes) if sizes else 0} max {max(sizes) if sizes else 0}"
      + (f"; corrupted {corrupt[:10]}" if corrupt else ""))
dupimg = {h: ids for h, ids in hashes.items() if len(ids) > 1}
R["byte_identical_images_under_different_ids"] = list(dupimg.values())[:50]
print(f"[INFO] byte-identical images under different ids: {len(dupimg)} groups (informational; not an error)")

# ---------------------------------------------------------------- 4. public copy = local copy
hc = json.load(open(os.path.join(DATA_DIR, "image_sha256_check.json")))
bad_h = [fn for fn, h in hc.items() if sha256(os.path.join(IMG_DIR, fn)) != h]
check("4a 60 sampled public images byte-identical to the laptop copy", not bad_h, f"{60 - len(bad_h)}/60")

# ---------------------------------------------------------------- 5. test isolation (static, without reading test)
src = None
for cand in ("/kaggle/working/vlm_train.py", os.path.join(os.path.dirname(os.path.abspath(__file__)), "vlm_train.py")
             if "__file__" in globals() else ""):
    if cand and os.path.exists(cand):
        src = open(cand, encoding="utf-8").read(); break
if src is None:
    print("[INFO] 5a skipped here: vlm_train.py not on disk yet (it is written by the notebook's %%writefile cell)")
else:
    opens = re.findall(r'open\(os\.path\.join\(data_dir, f"\{split\}\.jsonl"\)', src)
    test_refs = re.findall(r"test_seen|test_unseen|test\.jsonl|[\"'/]test[\"'/]", src)
    check("5a training script reads only train.jsonl and val.jsonl; no test file or folder named in the code",
          'for split in ("train", "val")' in src and len(opens) == 1 and not test_refs,
          f"jsonl opens {len(opens)}; test references {test_refs}")

print("\nSUMMARY:", "ALL CHECKS PASSED" if not R["problems"] else f"{len(R['problems'])} PROBLEM(S): {R['problems']}")
if REPORT:
    with open(REPORT, "w") as f:
        json.dump(R, f, indent=1)
    print("report saved to", REPORT)
