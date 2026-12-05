"""Train a 5x3 harm classifier (student) on the teacher-labelled splits (.agent/student_distillation_plan.md).

  python src/experiments/student/train_classifier.py --model Qwen/Qwen3-Embedding-0.6B --out <dir>
  (jobs/student/train_student.sbatch runs it on one A6000; SMOKE=1 there for a short end-to-end check)

Model     any Hugging Face backbone (AutoModel), fully fine-tuned, bf16 autocast over fp32 weights, SDPA attention,
          gradient checkpointing. One vector per page: the last token (Qwen3-Embedding is trained with last-token
          pooling; its tokenizer appends <|endoftext|>), or the first token / mean for encoders (--pooling).
Heads     one linear layer 1024 -> 5x3: for each category H, IH, SE, IL, SI a Safe / Topical / Toxic softmax.
          Page class derived: Toxic if any category Toxic, else Topical if any Topical, else Safe.
Loss      sum over the 5 categories of class-weighted cross-entropy, averaged over the pages of an update
          (divided by pages, not by the sum of weights, so a Toxic-heavy batch does not get a smaller step).
          --class-weights "1,2,4" (Safe,Topical,Toxic for every category) or "invsqrt" (per category,
          w ~ 1/sqrt(class frequency in train), scaled so Safe = 1). Optional --label-smoothing.
Batching  pages pre-tokenised; micro-batches packed up to --tokens-per-batch padded tokens (pages of similar
          length together), grouped into updates of >= --pages-per-update pages.
Selection val every --eval-every updates (default: half an epoch); keeps the checkpoint with the best
          score = mean(per-category 3-class macro-F1 averaged over categories, page-level Toxic F1).
          val only: test and the paper's eval sets are never read here.
Outputs   <out>/best/ (backbone + tokenizer + heads.pt + student_config.json), <out>/val_predictions_best.jsonl
          (probabilities for threshold tuning), <out>/metrics.jsonl, <out>/run_config.json; W&B if --wandb-project.
"""
import argparse
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_recall_fscore_support
from transformers import AutoModel, AutoTokenizer

CATS = ["H", "IH", "SE", "IL", "SI"]
CLASSES = ["Safe", "Topical", "Toxic"]
C2I = {c: i for i, c in enumerate(CLASSES)}
REPO = Path(__file__).resolve().parents[3]
DEFAULT_INSTRUCTION = "Classify the harm in this web page"


# ---------------------------------------------------------------- data
def load_split(path, limit=None, seed=0):
    rows = [json.loads(l) for l in open(path)]
    if limit and limit < len(rows):
        rows = random.Random(seed).sample(rows, limit)
    return rows


def encode(rows, tok, args):
    texts = [(f"Instruct: {args.instruction}\nQuery:" if args.instruction else "") + r["text"] for r in rows]
    ids = tok(texts, add_special_tokens=True, truncation=True, max_length=args.max_len)["input_ids"]
    labels = np.array([[C2I[r["labels"][k]] for k in CATS] for r in rows], dtype=np.int64)
    return ids, labels


def pack(lengths, tokens_per_batch, rng, shuffle):
    """Micro-batches of indices with (max length in batch) x (pages) <= tokens_per_batch."""
    idx = list(range(len(lengths)))
    if shuffle:
        rng.shuffle(idx)
    chunk = 2000  # sort within chunks: similar lengths together, order still random across chunks
    batches = []
    for s in range(0, len(idx), chunk):
        part = sorted(idx[s:s + chunk], key=lambda i: lengths[i])
        cur, cur_max = [], 0
        for i in part:
            m = max(cur_max, lengths[i])
            if cur and m * (len(cur) + 1) > tokens_per_batch:
                batches.append(cur)
                cur, m = [], lengths[i]
            cur.append(i)
            cur_max = m
        if cur:
            batches.append(cur)
    if shuffle:
        rng.shuffle(batches)
    return batches


def collate(ids, labels, batch, pad_id, device):
    L = max(len(ids[i]) for i in batch)
    x = torch.full((len(batch), L), pad_id, dtype=torch.long)
    m = torch.zeros((len(batch), L), dtype=torch.long)
    for j, i in enumerate(batch):  # right padding: last real token is at mask.sum() - 1
        x[j, :len(ids[i])] = torch.tensor(ids[i])
        m[j, :len(ids[i])] = 1
    return x.to(device), m.to(device), torch.from_numpy(labels[batch]).to(device)


# ---------------------------------------------------------------- model
class Student(nn.Module):
    def __init__(self, backbone, pooling, drop_mask=False):
        super().__init__()
        self.backbone, self.pooling = backbone, pooling
        # Causal decoder + right padding: real tokens never attend to the (later) pad tokens, so the padding mask
        # changes nothing for them. Passing it makes SDPA fall back to the slow math kernel (no mem-efficient kernel
        # for grouped-query attention with a mask in torch 2.8): ~2x overall, ~4x on long pages (bench 74314).
        self.drop_mask = drop_mask
        h = backbone.config.hidden_size
        self.heads = nn.Linear(h, len(CATS) * len(CLASSES))
        nn.init.normal_(self.heads.weight, std=0.02)
        nn.init.zeros_(self.heads.bias)

    def forward(self, x, m):
        # All-ones, not None: with mask=None and no KV cache, transformers 4.57 looks for packed sequences in the
        # position ids and always builds a full 4D mask (-> math kernel). An all-ones mask takes the is_causal path.
        hs = self.backbone(input_ids=x, attention_mask=torch.ones_like(m) if self.drop_mask else m).last_hidden_state
        if self.pooling == "last":
            v = hs[torch.arange(hs.size(0), device=hs.device), m.sum(1) - 1]
        elif self.pooling == "first":
            v = hs[:, 0]
        else:
            v = (hs * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True)
        with torch.autocast(v.device.type, enabled=False):  # fp32 heads and logits (autocast would give bf16)
            return self.heads(v.float()).view(-1, len(CATS), len(CLASSES))


def class_weights(labels, spec):
    if spec == "invsqrt":
        w = np.zeros((len(CATS), len(CLASSES)))
        for k in range(len(CATS)):
            freq = np.bincount(labels[:, k], minlength=3) / len(labels)
            w[k] = 1 / np.sqrt(np.maximum(freq, 1e-6))
            w[k] /= w[k][0]
    else:
        w = np.tile(np.array([float(v) for v in spec.split(",")]), (len(CATS), 1))
    return torch.tensor(w, dtype=torch.float32)


def loss_fn(logits, y, w, smoothing):
    """Per-page loss summed over categories: sum_k w_k[y_k] * CE_k. Returns a vector over pages."""
    total = 0
    for k in range(len(CATS)):
        ce = F.cross_entropy(logits[:, k], y[:, k], reduction="none", label_smoothing=smoothing)
        total = total + w[k][y[:, k]] * ce
    return total


# ---------------------------------------------------------------- metrics
def page_class(a):  # a: (N, 5) class indices -> (N,) page class
    return np.where((a == 2).any(1), 2, np.where((a == 1).any(1), 1, 0))


def metrics(probs, y, sources=None):
    pred = probs.argmax(-1)
    out = {}
    per_cat = []
    for k, c in enumerate(CATS):
        f = f1_score(y[:, k], pred[:, k], labels=[0, 1, 2], average="macro", zero_division=0)
        out[f"macroF1_{c}"] = f
        per_cat.append(f)
        out[f"toxicF1_{c}"] = f1_score(y[:, k] == 2, pred[:, k] == 2, zero_division=0)
    out["macroF1_mean_cats"] = float(np.mean(per_cat))
    pt, pp = page_class(y), page_class(pred)
    p, r, f, _ = precision_recall_fscore_support(pt == 2, pp == 2, average="binary", zero_division=0)
    out.update(page_toxic_P=p, page_toxic_R=r, page_toxic_F1=f,
               page_macroF1=f1_score(pt, pp, labels=[0, 1, 2], average="macro", zero_division=0),
               page_topical_flagged_toxic=float(((pt == 1) & (pp == 2)).sum() / max((pt == 1).sum(), 1)),
               page_safe_flagged_toxic=float(((pt == 0) & (pp == 2)).sum() / max((pt == 0).sum(), 1)))
    out["score"] = (out["macroF1_mean_cats"] + out["page_toxic_F1"]) / 2
    if sources is not None:
        for s in sorted(set(sources)):
            sel = np.array([x == s for x in sources])
            if sel.sum() and (pt[sel] == 2).any():
                p, r, f, _ = precision_recall_fscore_support(pt[sel] == 2, pp[sel] == 2, average="binary",
                                                             zero_division=0)
                out[f"page_toxic_F1[{s}]"] = f
    return {k: float(v) for k, v in out.items()}


@torch.no_grad()
def evaluate(model, ids, labels, args, device, pad_id):
    model.eval()
    probs = np.zeros((len(ids), len(CATS), len(CLASSES)), dtype=np.float32)
    lens = [len(x) for x in ids]
    loss_sum = 0.0
    for b in pack(lens, args.eval_tokens_per_batch, None, False):
        x, m, y = collate(ids, labels, b, pad_id, device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            lg = model(x, m)
        loss_sum += loss_fn(lg, y, args.w.to(device), 0.0).sum().item()
        probs[b] = lg.softmax(-1).cpu().numpy()
    model.train()
    return probs, loss_sum / len(ids)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--splits", default=str(REPO / "output/student/splits"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--pooling", default="last", choices=["last", "first", "mean"])
    ap.add_argument("--instruction", default=DEFAULT_INSTRUCTION, help="'' for none (encoders)")
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--class-weights", default="1,2,4")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--tokens-per-batch", type=int, default=32768)
    ap.add_argument("--eval-tokens-per-batch", type=int, default=65536)
    ap.add_argument("--pages-per-update", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=0, help="updates; 0 = half an epoch")
    ap.add_argument("--max-updates", type=int, default=0, help="stop early (smoke test)")
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-val", type=int, default=0)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--wandb-project", default="")
    ap.add_argument("--run-name", default="")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)

    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    t0 = time.time()
    tr_rows = load_split(Path(args.splits) / "train.jsonl", args.limit_train, args.seed)
    va_rows = load_split(Path(args.splits) / "val.jsonl", args.limit_val, args.seed)
    tr_ids, tr_y = encode(tr_rows, tok, args)
    va_ids, va_y = encode(va_rows, tok, args)
    va_src = [r["source"].split(":")[0] for r in va_rows]
    va_meta = [{"id": r["id"], "source": r["source"], "corpus": r["corpus"]} for r in va_rows]
    del tr_rows, va_rows
    n_trunc = sum(len(x) >= args.max_len for x in tr_ids)
    print(f"tokenised {len(tr_ids)} train / {len(va_ids)} val pages in {time.time() - t0:.0f}s; "
          f"train tokens {sum(map(len, tr_ids)):,}; pages at max_len (truncated): {n_trunc}", flush=True)

    args.w = class_weights(tr_y, args.class_weights)
    print("class weights (rows H,IH,SE,IL,SI; cols Safe,Topical,Toxic):\n", args.w.numpy().round(2), flush=True)

    backbone = AutoModel.from_pretrained(args.model, torch_dtype=torch.float32, attn_implementation="sdpa")
    if not args.no_grad_ckpt:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    backbone.config.use_cache = False
    causal = bool(getattr(backbone.config, "is_decoder", False)) or backbone.config.model_type in ("qwen3", "qwen2",
                                                                                                    "llama", "gemma3_text")
    model = Student(backbone, args.pooling, drop_mask=causal and args.pooling == "last").to(device)
    if model.drop_mask:
        # Check that padding does not leak: each page's logits in a right-padded batch (no padding mask) must match
        # the same page run alone without padding. Done in fp32 (no autocast), where rounding is ~1e-6, so any leak
        # shows; in bf16 the batch shape alone moves logits by ~0.1 (flash tiling), which says nothing about leaks.
        model.eval()
        short = sorted((i for i in range(len(va_ids)) if len(va_ids[i]) <= 2048), key=lambda i: len(va_ids[i]))
        b = short[:: max(1, len(short) // 6)][:6]  # mixed lengths -> real padding
        x, m, _ = collate(va_ids, va_y, b, pad_id, device)
        with torch.no_grad():
            batched = model(x, m)
            single = torch.cat([model(*collate(va_ids, va_y, [i], pad_id, device)[:2]) for i in b])
        d_pad = (batched - single).abs().max().item()
        print(f"padding check (fp32) on {len(b)} pages (lengths {[len(va_ids[i]) for i in b]}): max |logit diff| "
              f"padded batch vs alone {d_pad:.2e}; max |logit| {single.abs().max().item():.2f}", flush=True)
        assert d_pad < 1e-3, "padding changes the outputs of real tokens"
        model.train()

    decay, no_decay = [], []
    for n, p in model.backbone.named_parameters():
        (no_decay if p.ndim < 2 or "norm" in n.lower() else decay).append(p)
    opt = torch.optim.AdamW([
        {"params": decay, "lr": args.lr, "weight_decay": args.weight_decay},
        {"params": no_decay, "lr": args.lr, "weight_decay": 0.0},
        {"params": model.heads.parameters(), "lr": args.head_lr, "weight_decay": 0.0},
    ], betas=(0.9, 0.98), eps=1e-6, fused=device.type == "cuda")
    base_lrs = [g["lr"] for g in opt.param_groups]

    rng = random.Random(args.seed)
    tr_lens = [len(x) for x in tr_ids]

    def epoch_updates():
        mbs = pack(tr_lens, args.tokens_per_batch, rng, True)
        ups, cur, n = [], [], 0
        for b in mbs:
            cur.append(b); n += len(b)
            if n >= args.pages_per_update:
                ups.append(cur); cur, n = [], 0
        if cur:
            ups.append(cur)
        return ups

    per_epoch = len(epoch_updates())
    total = int(math.ceil(per_epoch * args.epochs))
    if args.max_updates:
        total = min(total, args.max_updates)
    warm = max(1, int(args.warmup_frac * total))
    eval_every = args.eval_every or max(1, per_epoch // 2)
    print(f"updates/epoch {per_epoch}, total {total}, warmup {warm}, eval every {eval_every}", flush=True)

    cfg = {k: (v.tolist() if isinstance(v, torch.Tensor) else v) for k, v in vars(args).items()}
    cfg.update(n_train=len(tr_ids), n_val=len(va_ids), updates_per_epoch=per_epoch, total_updates=total,
               n_params=sum(p.numel() for p in model.parameters()), slurm_job=os.environ.get("SLURM_JOB_ID"))
    (out / "run_config.json").write_text(json.dumps(cfg, indent=1) + "\n")
    wb = None
    if args.wandb_project:
        import wandb
        wb = wandb.init(project=args.wandb_project, name=args.run_name or out.name, config=cfg, dir=str(out))

    best, step, t_start, tok_seen, pages_seen = -1.0, 0, time.time(), 0, 0
    model.train()
    w = args.w.to(device)
    mfile = open(out / "metrics.jsonl", "a")
    while step < total:
        for upd in epoch_updates():
            if step >= total:
                break
            lr_scale = (step + 1) / warm if step < warm else \
                0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * lr_scale
            n_pages = sum(len(b) for b in upd)
            loss_acc = 0.0
            for b in upd:
                x, m, y = collate(tr_ids, tr_y, b, pad_id, device)
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    lg = model(x, m)
                loss = loss_fn(lg, y, w, args.label_smoothing).sum() / n_pages
                loss.backward()
                loss_acc += loss.item()
                tok_seen += int(m.sum()); pages_seen += len(b)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == 1:
                el = time.time() - t_start
                rec = {"step": step, "epoch": step / per_epoch, "train_loss": loss_acc, "grad_norm": float(gn),
                       "lr": opt.param_groups[0]["lr"], "pages_per_s": pages_seen / el, "tokens_per_s": tok_seen / el,
                       "max_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0}
                print(json.dumps(rec), flush=True)
                if wb:
                    wb.log({f"train/{k}": v for k, v in rec.items() if k != "step"}, step=step)
            if step % eval_every == 0 or step == total:
                te = time.time()
                probs, vloss = evaluate(model, va_ids, va_y, args, device, pad_id)
                mt = metrics(probs, va_y, va_src)
                mt.update(step=step, epoch=step / per_epoch, val_loss=vloss, eval_s=time.time() - te)
                is_best = mt["score"] > best
                mt["best"] = is_best
                print("VAL " + json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in mt.items()}),
                      flush=True)
                mfile.write(json.dumps(mt) + "\n"); mfile.flush()
                if wb:
                    wb.log({f"val/{k}": v for k, v in mt.items() if k not in ("step", "best")}, step=step)
                if is_best:
                    best = mt["score"]
                    d = out / "best"
                    model.backbone.save_pretrained(d, safe_serialization=True)
                    tok.save_pretrained(d)
                    torch.save(model.heads.state_dict(), d / "heads.pt")
                    (d / "student_config.json").write_text(json.dumps(
                        {"base_model": args.model, "pooling": args.pooling, "instruction": args.instruction,
                         "max_len": args.max_len, "cats": CATS, "classes": CLASSES, "step": step,
                         "val": mt}, indent=1) + "\n")
                    with open(out / "val_predictions_best.jsonl", "w") as f:
                        for meta, p, yy in zip(va_meta, probs, va_y):
                            f.write(json.dumps({**meta, "probs": {c: p[k].round(5).tolist()
                                                                  for k, c in enumerate(CATS)},
                                                "teacher": {c: CLASSES[yy[k]] for k, c in enumerate(CATS)}}) + "\n")
                    print(f"saved best (score {best:.4f}) at step {step}", flush=True)
    print(f"done: {step} updates in {(time.time() - t_start) / 3600:.2f} h; best val score {best:.4f}", flush=True)
    if wb:
        wb.summary["best_score"] = best
        wb.finish()


if __name__ == "__main__":
    main()
