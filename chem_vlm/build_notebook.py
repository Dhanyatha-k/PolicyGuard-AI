"""
LOCAL helper: builds chem_vlm/chem_vlm_qwen2vl2b_lora.ipynb from chem_vlm/vlm_train.py.
Reads vlm_train.py, writes ONE new notebook file; refuses to overwrite an existing one.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "chem_vlm_qwen2vl2b_lora.ipynb")
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists; refusing to overwrite.")
script = open(os.path.join(HERE, "vlm_train.py"), encoding="utf-8").read()


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


cells = [
    md("""
# CHEM: Qwen2-VL-2B + LoRA + classifier head (Hateful Memes, train + val only)
* Accelerator: **GPU T4 x2**. Internet: **On**. Inputs: your private `chem-vlm-trainval` dataset + the public
  `facebook-hateful-meme-dataset` (images).
* Set `MODE` in the next cell: `"smoke"` first (about 15-25 min), then `"train"` (run with **Save Version -> Save & Run All**).
* No test data is uploaded or read. Checkpoint and threshold selection happen on validation only.
"""),
    code("""
MODE = "smoke"          # "smoke" first; change to "train" only after the smoke report passed and Claude/you approved
SEEDS = [42, 43]        # one seed per T4, in parallel
RUN_SEED_44 = False     # optional third seed afterwards, only if time allows
RESUME_FROM = ""        # e.g. "/kaggle/input/<your-previous-run-output>" if a training session died
EPOCHS = 2.0
"""),
    code("""
import os, sys, glob, subprocess, importlib, json, time
os.environ["HF_HOME"] = "/tmp/hf"                  # model cache outside /kaggle/working (keeps outputs small)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
if importlib.util.find_spec("peft") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft"], check=True)
import transformers, peft, torch
print("transformers", transformers.__version__, "| peft", peft.__version__, "| torch", torch.__version__)
from packaging.version import Version
assert Version(transformers.__version__) >= Version("4.45.0"), "Qwen2-VL needs transformers >= 4.45"
assert torch.cuda.device_count() >= 1, "No GPU: set Accelerator to GPU T4 x2"

# locate inputs
DATA_DIR = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/image_sha256_check.json", recursive=True)]
assert len(DATA_DIR) == 1, f"private train/val dataset not found or found twice: {DATA_DIR}"
DATA_DIR = DATA_DIR[0]
IMG_DIR = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/img/01235.png", recursive=True)]
assert IMG_DIR, "public Hateful Memes image folder (…/img) not found: attach facebook-hateful-meme-dataset"
IMG_DIR = IMG_DIR[0]
print("DATA_DIR", DATA_DIR, "| IMG_DIR", IMG_DIR, "|", len(os.listdir(IMG_DIR)), "images")
assert not glob.glob(os.path.join(DATA_DIR, "*test*")), "test files must not be in the private dataset"
"""),
    code("%%writefile /kaggle/working/vlm_train.py\n" + script),
    code("""
def launch(seed, gpu, mode, extra=()):
    out = f"/kaggle/working/{mode}_seed{seed}"
    os.makedirs(out, exist_ok=True)
    cmd = [sys.executable, "/kaggle/working/vlm_train.py", "--mode", mode, "--seed", str(seed),
           "--data_dir", DATA_DIR, "--img_dir", IMG_DIR, "--out", out, "--epochs", str(EPOCHS), *extra]
    if RESUME_FROM:
        cmd += ["--resume_from", os.path.join(RESUME_FROM, f"{mode}_seed{seed}")]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    return subprocess.Popen(cmd, env=env, stdout=open(os.path.join(out, "stdout.txt"), "a"), stderr=subprocess.STDOUT), out

def tail(path, n=3):
    try:
        return "".join(open(path).readlines()[-n:])
    except FileNotFoundError:
        return ""

def wait(procs, every=300):
    while any(p.poll() is None for p, _ in procs):
        time.sleep(every)
        for p, out in procs:
            print(f"--- {out} (running={p.poll() is None})\\n{tail(os.path.join(out, 'log.txt'))}", flush=True)
    for p, out in procs:
        print(f"=== {out} exit code {p.returncode}\\n{tail(os.path.join(out, 'stdout.txt'), 15)}")
"""),
    code("""
# SMOKE TEST: 50 optimizer steps on 200 train memes, one T4. Stop rules: NaN loss, or > 2 h per epoch.
if MODE == "smoke":
    p, out = launch(42, 0, "smoke")
    wait([(p, out)], every=60)
    print(open(os.path.join(out, "smoke_report.json")).read() if os.path.exists(os.path.join(out, "smoke_report.json"))
          else "no smoke report: see stdout above")
"""),
    code("""
# TRAINING: seeds 42 and 43 in parallel (one per T4), val every 250 steps, checkpoints every 250 steps.
if MODE == "train":
    procs = [launch(s, g, "train") for g, s in enumerate(SEEDS[:torch.cuda.device_count()])]
    wait(procs)
    if RUN_SEED_44:
        wait([launch(44, 0, "train")])
"""),
    code("""
# Summary of what to download (Output tab -> download): val_probs_best.csv, history.json, log.txt, best_trainable.pt
for h in sorted(glob.glob("/kaggle/working/*_seed*/history.json")):
    s = json.load(open(h))
    print(h, "| best val614 AUROC", round(s["best_auc"], 4), "at step", s["best_step"],
          "| non-finite", s["nonfinite_loss"], "| overflow skips", s["overflow_skips"])
for f in sorted(glob.glob("/kaggle/working/**/*", recursive=True)):
    if os.path.isfile(f):
        print(f"{os.path.getsize(f)/2**20:8.1f} MB  {f}")
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
with open(OUT, "w", encoding="utf-8", newline="\n") as f:
    json.dump(nb, f, indent=1)
print("wrote", OUT)
