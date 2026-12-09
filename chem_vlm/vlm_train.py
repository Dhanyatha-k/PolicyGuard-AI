"""
CHEM - Qwen2-VL-2B-Instruct + LoRA + classifier head, for Kaggle "GPU T4 x2" (one seed per T4).

Runs ON KAGGLE (embedded in chem_vlm_qwen2vl2b_lora.ipynb by build_notebook.py). Train + val only:
the private dataset holds no test data and this script never looks for any.

Model:  image + prompt -> Qwen2-VL-2B (vision tower frozen, LoRA r=16 on the language model's
        q/k/v/o/gate/up/down projections) -> hidden state of the last prompt token
        -> (a) classifier head  Dropout(0.1)+Linear(1536,1)  -> p_head   (REPORTED probability)
           (b) LM head logits for the next token "Yes"/"No"   -> p_yesno  (diagnostic only)
Loss:   BCE(head) + LM_WEIGHT * cross-entropy(next token = "Yes" if harmful else "No")
Select: checkpoint with the best val614 AUROC of p_head (threshold is chosen later, locally, on val).

Modes:
  --mode smoke : 50 optimizer steps on 200 train memes + timing on 64 val memes + save/reload test.
                 Prints peak memory, s/step, NaN/overflow counts, projected epoch time and STOP flags.
  --mode train : full run (default 2 epochs), val every 250 steps, checkpoint every 250 steps,
                 resumes automatically from the newest checkpoint in --out or --resume_from.
"""
import argparse
import glob
import hashlib
import inspect
import json
import math
import os
import random
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
PROMPT = ('Meme text: "{text}"\n'
          "Is this meme hateful, meaning it attacks people based on race, ethnicity, religion, nationality, "
          "sex, gender, sexual orientation, disability or immigration status? Answer Yes or No.")


# ------------------------------------------------------------------------------------------- args
def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "train"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data_dir", required=True, help="private dataset folder (train.jsonl, val.jsonl, extra_val_img/)")
    ap.add_argument("--img_dir", required=True, help="public Kaggle image folder (…/data/img)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume_from", default="", help="folder of a previous run's output to resume from")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--micro_bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--lm_weight", type=float, default=1.0)
    ap.add_argument("--min_pixels", type=int, default=224 * 224)
    ap.add_argument("--max_pixels", type=int, default=448 * 448)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--ckpt_every", type=int, default=250)
    ap.add_argument("--patience", type=int, default=3, help="evaluations without val-AUROC gain before stopping")
    ap.add_argument("--eval_bs", type=int, default=8)
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp16",
                    help="fp16 = fp16 base weights + autocast + GradScaler; fp32 = fallback if fp16 gives NaN")
    ap.add_argument("--smoke_steps", type=int, default=50)
    ap.add_argument("--smoke_n", type=int, default=200)
    return ap.parse_args()


def log(msg, path=None):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ------------------------------------------------------------------------------------------- data
def load_rows(data_dir, img_dir):
    rows = {}
    for split in ("train", "val"):
        with open(os.path.join(data_dir, f"{split}.jsonl"), encoding="utf-8") as f:
            rows[split] = [json.loads(l) for l in f if l.strip()]
    # the 114 extra val images may sit in extra_val_img/ or in a folder Kaggle made when unzipping: search all
    extra = {os.path.basename(p): p for p in glob.glob(os.path.join(data_dir, "**", "*.png"), recursive=True)}
    for split, rs in rows.items():
        for r in rs:
            p = os.path.join(img_dir, r["img_file"])
            if not os.path.exists(p):
                p = extra.get(r["img_file"], "")
            assert p and os.path.exists(p), f"image not found for {split} id {r['id']}"
            r["path"] = p
    assert len(rows["train"]) == 8500 and len(rows["val"]) == 614, {k: len(v) for k, v in rows.items()}
    assert not ({r["id"] for r in rows["train"]} & {r["id"] for r in rows["val"]})
    return rows["train"], rows["val"]


def verify_hashes(data_dir, img_dir):
    with open(os.path.join(data_dir, "image_sha256_check.json")) as f:
        checks = json.load(f)
    bad = [fn for fn, h in checks.items()
           if hashlib.sha256(open(os.path.join(img_dir, fn), "rb").read()).hexdigest() != h]
    assert not bad, f"public Kaggle images differ from the local copy: {bad[:5]}"
    return len(checks)


class Collator:
    def __init__(self, processor):
        self.p = processor

    def __call__(self, rows):
        texts, images = [], []
        for r in rows:
            msgs = [{"role": "user", "content": [{"type": "image"},
                                                 {"type": "text", "text": PROMPT.format(text=r["text"])}]}]
            texts.append(self.p.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            images.append(Image.open(r["path"]).convert("RGB"))
        enc = self.p(text=texts, images=images, padding=True, return_tensors="pt")
        enc["labels_cls"] = torch.tensor([float(r["label"]) for r in rows])
        return enc


# ------------------------------------------------------------------------------------------ model
class VLMClassifier(nn.Module):
    def __init__(self, peft_model, hidden, yes_id, no_id, keep_kw):
        super().__init__()
        self.m = peft_model
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden, 1)).float()
        self.yes_id, self.no_id, self.keep_kw = yes_id, no_id, keep_kw

    def forward(self, batch):
        kw = dict(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                  pixel_values=batch["pixel_values"], image_grid_thw=batch["image_grid_thw"],
                  output_hidden_states=True, use_cache=False)
        if self.keep_kw:
            kw[self.keep_kw] = 1                       # only last-position logits (saves ~0.6 GB)
        out = self.m(**kw)
        h = out.hidden_states[-1][:, -1, :].float()    # left padding -> last position = last prompt token
        lm_logits = out.logits[:, -1, :].float()       # next-token logits (answer position)
        cls_logit = self.head(h).squeeze(-1)
        yn = torch.stack([lm_logits[:, self.yes_id], lm_logits[:, self.no_id]], -1)
        return cls_logit, lm_logits, yn


def build(args, device):
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    from peft import LoraConfig, get_peft_model

    processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=args.min_pixels, max_pixels=args.max_pixels)
    processor.tokenizer.padding_side = "left"
    dtype = torch.float16 if args.precision == "fp16" else torch.float32
    base = Qwen2VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=dtype, attn_implementation="sdpa")
    base.config.use_cache = False
    for p in base.parameters():
        p.requires_grad_(False)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, bias="none",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    pm = get_peft_model(base, lcfg)
    for n, p in pm.named_parameters():                 # LoRA weights in fp32 (stable with GradScaler)
        if p.requires_grad:
            p.data = p.data.float()
    lora_in_visual = [n for n, p in pm.named_parameters() if p.requires_grad and "visual" in n]
    assert not lora_in_visual, f"LoRA leaked into the vision tower: {lora_in_visual[:3]}"

    tok = processor.tokenizer
    yes = tok.encode("Yes", add_special_tokens=False)
    no = tok.encode("No", add_special_tokens=False)
    assert len(yes) == 1 and len(no) == 1, (yes, no)
    params = inspect.signature(type(base).forward).parameters
    keep_kw = "logits_to_keep" if "logits_to_keep" in params else (
        "num_logits_to_keep" if "num_logits_to_keep" in params else None)
    hidden = base.config.hidden_size if hasattr(base.config, "hidden_size") else base.config.text_config.hidden_size
    model = VLMClassifier(pm, hidden, yes[0], no[0], keep_kw).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return processor, model, n_train, keep_kw


def make_optimizer(model, args, total_steps):
    lora = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("head.")]
    head = list(model.head.parameters())
    opt = torch.optim.AdamW([{"params": lora, "lr": args.lr}, {"params": head, "lr": args.head_lr}],
                            weight_decay=args.wd)
    warm = max(1, int(args.warmup * total_steps))

    def lam(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total_steps - warm))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    return opt, sched


def trainable_state(model):
    return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}


def to_dev(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def amp_ctx(args):
    return torch.autocast("cuda", dtype=torch.float16, enabled=(args.precision == "fp16"))


@torch.no_grad()
def evaluate(model, rows, collate, args, device):
    model.eval()
    p_head, p_yn = [], []
    for i in range(0, len(rows), args.eval_bs):
        b = to_dev(collate(rows[i:i + args.eval_bs]), device)
        with amp_ctx(args):
            cls, _, yn = model(b)
        p_head += torch.sigmoid(cls.float()).cpu().tolist()
        p_yn += torch.softmax(yn.float(), -1)[:, 0].cpu().tolist()
    model.train()
    y = np.array([r["label"] for r in rows])
    from sklearn.metrics import roc_auc_score
    return np.array(p_head), np.array(p_yn), float(roc_auc_score(y, p_head)), float(roc_auc_score(y, p_yn))


def save_probs(path, rows, p_head, p_yn, step):
    with open(path, "w", encoding="utf-8") as f:
        f.write("id,label,source,p_head,p_yesno,step\n")
        for r, a, b in zip(rows, p_head, p_yn):
            f.write(f"{r['id']},{r['label']},{r['source']},{a:.6f},{b:.6f},{step}\n")


def save_ckpt(path, model, opt, sched, scaler, state):
    tmp = path + ".tmp"
    os.makedirs(tmp, exist_ok=True)
    torch.save({"trainable": trainable_state(model), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "scaler": scaler.state_dict(), "state": state,
                "rng": {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state_all()}}, os.path.join(tmp, "ckpt.pt"))
    if os.path.exists(path):
        shutil.rmtree(path)
    os.replace(tmp, path)                              # atomic: a half-written checkpoint is never picked up


def latest_ckpt(dirs):
    found = []
    for d in dirs:
        if d and os.path.isdir(d):
            found += glob.glob(os.path.join(d, "**", "ckpt_step*", "ckpt.pt"), recursive=True)
    found = [f for f in found if ".tmp" not in f]
    return max(found, key=lambda f: int(f.split("ckpt_step")[-1].split(os.sep)[0])) if found else None


# ------------------------------------------------------------------------------------------ train
def main():
    args = get_args()
    os.makedirs(args.out, exist_ok=True)
    LOG = os.path.join(args.out, "log.txt")
    device = torch.device("cuda:0")                    # CUDA_VISIBLE_DEVICES picks the physical card
    set_seed(args.seed)
    log(f"args {vars(args)}", LOG)
    log(f"GPU {torch.cuda.get_device_name(0)}, torch {torch.__version__}", LOG)

    train_rows, val_rows = load_rows(args.data_dir, args.img_dir)
    log(f"hash check: {verify_hashes(args.data_dir, args.img_dir)}/60 public images byte-identical; "
        f"train {len(train_rows)}, val {len(val_rows)}", LOG)

    processor, model, n_train, keep_kw = build(args, device)
    collate = Collator(processor)
    import transformers, peft
    log(f"transformers {transformers.__version__}, peft {peft.__version__}, trainable params {n_train/1e6:.1f} M, "
        f"logits_to_keep kw: {keep_kw}", LOG)

    if args.mode == "smoke":
        rng = np.random.default_rng(args.seed)
        train_rows = [train_rows[i] for i in rng.permutation(len(train_rows))[:args.smoke_n]]
        total_steps = args.smoke_steps
    else:
        total_steps = int(math.ceil(args.epochs * len(train_rows) / (args.micro_bs * args.accum)))
    opt, sched = make_optimizer(model, args, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(args.precision == "fp16"))

    st = {"step": 0, "micro": 0, "best_auc": -1.0, "best_step": 0, "bad": 0, "history": [],
          "nonfinite_loss": 0, "overflow_skips": 0}
    ck = latest_ckpt([args.out, args.resume_from]) if args.mode == "train" else None
    if ck:
        blob = torch.load(ck, map_location="cpu", weights_only=False)
        named = dict(model.named_parameters())
        for n, t in blob["trainable"].items():
            named[n].data.copy_(t.to(named[n].device, named[n].dtype))
        opt.load_state_dict(blob["opt"]); sched.load_state_dict(blob["sched"]); scaler.load_state_dict(blob["scaler"])
        st = blob["state"]
        random.setstate(blob["rng"]["py"]); np.random.set_state(blob["rng"]["np"])
        torch.set_rng_state(blob["rng"]["torch"]); torch.cuda.set_rng_state_all(blob["rng"]["cuda"])
        if args.resume_from and not ck.startswith(args.out):     # bring earlier outputs (best model, CSVs) along
            src = os.path.dirname(os.path.dirname(ck))
            for f in glob.glob(os.path.join(src, "*")):
                dst = os.path.join(args.out, os.path.basename(f))
                if not os.path.exists(dst) and "ckpt_step" not in f:
                    (shutil.copytree if os.path.isdir(f) else shutil.copy2)(f, dst)
        log(f"RESUMED from {ck} at step {st['step']} (micro {st['micro']})", LOG)

    model.train()
    torch.cuda.reset_peak_memory_stats()
    bce = nn.BCEWithLogitsLoss()
    per_epoch_micro = int(math.ceil(len(train_rows) / args.micro_bs))
    t0, t_steps, losses = time.time(), [], []
    t_last = t0
    done = st["step"] >= total_steps
    while not done:
        epoch = st["micro"] // per_epoch_micro
        order = np.random.default_rng(args.seed * 1000 + epoch).permutation(len(train_rows))
        k = st["micro"] % per_epoch_micro
        rows_b = [train_rows[i] for i in order[k * args.micro_bs:(k + 1) * args.micro_bs]]
        b = to_dev(collate(rows_b), device)
        y = b["labels_cls"]
        tgt = torch.where(y > 0.5, model.yes_id, model.no_id).long()
        with amp_ctx(args):
            cls, lm, _ = model(b)
        loss = bce(cls.float(), y) + args.lm_weight * F.cross_entropy(lm.float(), tgt)
        if not torch.isfinite(loss):
            st["nonfinite_loss"] += 1
            log(f"NON-FINITE loss at micro {st['micro']}", LOG)
        scaler.scale(loss / args.accum).backward()
        losses.append(float(loss.detach()))
        st["micro"] += 1
        if st["micro"] % args.accum == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scale_before = scaler.get_scale()
            scaler.step(opt); scaler.update()
            if scaler.is_enabled() and scaler.get_scale() < scale_before:
                st["overflow_skips"] += 1
            opt.zero_grad(set_to_none=True); sched.step()
            st["step"] += 1
            t_steps.append(time.time() - t_last)         # wall time of one optimizer step (accum micro-batches)
            t_last = time.time()
            if st["step"] % 10 == 0 or st["step"] == 1:
                el = time.time() - t0
                log(f"step {st['step']}/{total_steps} loss {np.mean(losses[-args.accum*10:]):.4f} "
                    f"lr {sched.get_last_lr()[0]:.2e} {el/ max(1, len(t_steps)):.1f}s/step "
                    f"peak {torch.cuda.max_memory_allocated()/2**30:.2f} GB", LOG)

            if args.mode == "train" and (st["step"] % args.eval_every == 0 or st["step"] >= total_steps):
                te = time.time()
                ph, py, auc, auc_yn = evaluate(model, val_rows, collate, args, device)
                save_probs(os.path.join(args.out, f"val_probs_step{st['step']}.csv"), val_rows, ph, py, st["step"])
                st["history"].append({"step": st["step"], "val_auroc_head": auc, "val_auroc_yesno": auc_yn,
                                      "train_loss_recent": float(np.mean(losses[-args.accum*50:]))})
                if auc > st["best_auc"]:
                    st.update(best_auc=auc, best_step=st["step"], bad=0)
                    save_probs(os.path.join(args.out, "val_probs_best.csv"), val_rows, ph, py, st["step"])
                    torch.save(trainable_state(model), os.path.join(args.out, "best_trainable.pt"))
                else:
                    st["bad"] += 1
                log(f"EVAL step {st['step']}: val614 AUROC head {auc:.4f} | yes/no {auc_yn:.4f} | best "
                    f"{st['best_auc']:.4f} @ {st['best_step']} | eval {time.time()-te:.0f}s", LOG)
                with open(os.path.join(args.out, "history.json"), "w") as f:
                    json.dump(st, f, indent=1)
                if st["bad"] >= args.patience:
                    log("early stop: no val-AUROC gain in the last evaluations", LOG)
                    done = True
            if args.mode == "train" and (st["step"] % args.ckpt_every == 0 or done or st["step"] >= total_steps):
                save_ckpt(os.path.join(args.out, f"ckpt_step{st['step']}"), model, opt, sched, scaler, st)
                for old in sorted(glob.glob(os.path.join(args.out, "ckpt_step*")),
                                  key=lambda d: int(d.split("ckpt_step")[-1].split(".")[0]))[:-2]:
                    if not old.endswith(".tmp"):
                        shutil.rmtree(old)             # keep only the newest 2 resume checkpoints (own output only)
            if st["step"] >= total_steps:
                done = True

    if args.mode == "train":
        log(f"FINISHED seed {args.seed}: best val614 AUROC {st['best_auc']:.4f} at step {st['best_step']}; "
            f"non-finite losses {st['nonfinite_loss']}, overflow skips {st['overflow_skips']}", LOG)
        return

    # ------------------------------------------------------------------ smoke-test report
    sps = float(np.median(t_steps[3:])) if len(t_steps) > 5 else float(np.mean(t_steps))
    sec_per_sample = sps / (args.micro_bs * args.accum)
    te = time.time()
    ph, py, auc, auc_yn = evaluate(model, val_rows[:64], collate, args, device)
    eval_per_meme = (time.time() - te) / 64
    peak = torch.cuda.max_memory_allocated() / 2**30
    ck_dir = os.path.join(args.out, "ckpt_smoke")
    save_ckpt(ck_dir, model, opt, sched, scaler, st)
    blob = torch.load(os.path.join(ck_dir, "ckpt.pt"), map_location="cpu", weights_only=False)
    reload_ok = all(torch.equal(blob["trainable"][n], t) for n, t in trainable_state(model).items())
    steps_per_epoch = math.ceil(8500 / (args.micro_bs * args.accum))
    evals_per_epoch = steps_per_epoch / args.eval_every
    epoch_min = (steps_per_epoch * sps + evals_per_epoch * 614 * eval_per_meme) / 60
    first, last = float(np.mean(losses[:args.accum * 5])), float(np.mean(losses[-args.accum * 5:]))
    rep = {"peak_mem_GB": round(peak, 2), "reserved_GB": round(torch.cuda.max_memory_reserved() / 2**30, 2),
           "sec_per_opt_step": round(sps, 2), "sec_per_train_meme": round(sec_per_sample, 3),
           "eval_sec_per_meme": round(eval_per_meme, 3), "nonfinite_losses": st["nonfinite_loss"],
           "overflow_skips": st["overflow_skips"], "loss_first5_steps": round(first, 4), "loss_last5_steps": round(last, 4),
           "val64_auroc_head_after_smoke": round(auc, 3), "ckpt_save_reload_ok": bool(reload_ok),
           "projected_min_per_epoch_one_T4": round(epoch_min, 1),
           "projected_hours_2_epochs_two_seeds_in_parallel": round(2 * epoch_min / 60 + 0.3, 2),
           "image_tokens_example": int(collate(val_rows[:1])["image_grid_thw"].prod().item() // 4)}
    rep["STOP_nan"] = rep["nonfinite_losses"] > 0
    rep["STOP_epoch_over_2h"] = rep["projected_min_per_epoch_one_T4"] > 120
    with open(os.path.join(args.out, "smoke_report.json"), "w") as f:
        json.dump(rep, f, indent=1)
    log("SMOKE REPORT " + json.dumps(rep), LOG)
    shutil.rmtree(ck_dir)
    if rep["STOP_nan"] or rep["STOP_epoch_over_2h"]:
        log("STOP: a stop rule fired. Do not start the seed runs; send smoke_report.json to Claude.", LOG)
        sys.exit(2)
    log("Smoke test passed both stop rules.", LOG)


if __name__ == "__main__":
    main()
