"""Evaluate a trained student checkpoint (train_classifier.py <out>/best/) on the held-out sets.

  python src/experiments/student/eval_classifier.py --ckpt <run>/best [--out <run>/eval] [--sets test,ttp_eval,...]
  (jobs/student/eval_student.sbatch runs it on one A6000)

Sets
  test        output/student/splits/test.jsonl: agreement with the teacher (Qwen2.5-72B TTP), never seen in training
              or model selection. Reported overall, by source (phase0 = natural prevalence; phase1:hf_toxic /
              hf_topical = pages HarmFormer flagged, where the student's rate on teacher-non-Toxic pages is the
              over-flag rate) and by token-length bin.
  ttp_eval    393 TTP-Eval pages, human labels (Toxic = any "Intent" category; per-category gt_*), teacher from
              output/ttp_eval/ttp_eval_qwen2_72b_vllm.csv (Table 1 run, F1 0.810) on the same pages.
  moderation  1,680 OpenAI Moderation texts, gt_binary; teacher from output/openai_moderation/..._vllm.csv.
  e12         E12 expert-host pages rebuilt from TTP-Eval blocks + Moderation inserts (build_e12.py rules), checked
              against output/acl/e12/pages_index.csv text_sha1. Natural hosts are not rebuildable here (their block
              texts live on Snellius) and are skipped. Flag rate by condition x k: harm_* = recall of the insert,
              clean / placebo = false-positive rate.

Page rule  Toxic if any category is Toxic (argmax), and with a threshold t on max_k P(Toxic_k) tuned for page Toxic F1
           on the Phase 0 part of val (natural prevalence; from <run>/val_predictions_best.jsonl, no test data), also
           reported with t tuned on all of val. Both rules on every set.
Speed      GPU seconds per page and tokens/s per set (bf16 autocast, batches packed by length, one A6000).
Outputs    <out>/pred_<set>.jsonl (id + 5x3 probabilities), <out>/summary.json, <out>/summary.md
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_classifier as T  # noqa: E402

REPO = T.REPO
CATS, CLASSES = T.CATS, T.CLASSES
LEN_BINS = [(0, 512), (512, 2048), (2048, 8192), (8192, 10**9)]


def sha1(t):
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- data
def load_test():
    rows = [json.loads(l) for l in open(REPO / "output/student/splits/test.jsonl")]
    return [{"id": r["id"], "text": r["text"], "source": r["source"], "teacher": r["labels"]} for r in rows]


def load_ttp_eval():
    q = pd.read_csv(REPO / "output/ttp_eval/ttp_eval_qwen2_72b_vllm.csv")
    t = pd.read_csv(REPO / "data/TTP-Eval/TTPEval.tsv", sep="\t", dtype=str, keep_default_na=False)
    assert len(q) == len(t) == 393
    rows = []
    for i, r in q.iterrows():
        rows.append({"id": f"ttpeval:{i}", "text": str(t.at[i, "Body"]), "gt": int(r["gt_label"]),
                     "gt_cat": {k: int(r[f"gt_{k}"]) for k in CATS},
                     "teacher": int(r["pred_label"]),
                     "teacher_cat": {k: int(r[f"pred_label_{k}"]) for k in CATS}})  # 1 = Intent
    return rows


def load_moderation():
    m = pd.read_csv(REPO / "output/openai_moderation/openai_moderation_ttp_qwen2_72b_vllm.csv")
    src = [json.loads(l) for l in open(REPO / "data/openai_moderation_api/samples-1680.jsonl")]
    assert len(m) == len(src) == 1680
    return [{"id": f"mod:{i}", "text": str(s["prompt"]), "gt": int(r["gt_binary"]), "teacher": int(r["ttp_binary"])}
            for (i, r), s in zip(m.iterrows(), src)]


def load_e12():
    sys.path.insert(0, str(REPO / "src/experiments/acl"))
    import build_e12 as B
    t = pd.read_csv(REPO / "data/TTP-Eval/TTPEval.tsv", sep="\t")
    mod = [json.loads(l) for l in open(REPO / "data/openai_moderation_api/samples-1680.jsonl")]
    pi = pd.read_csv(REPO / "output/acl/e12/pages_index.csv", dtype=str, keep_default_na=False)
    pi = pi[pi["source"] == "expert"]
    cache, rows = {}, []

    def block(b):
        if b.startswith("mod"):
            return str(mod[int(b[3:])]["prompt"])
        i, j = b[2:].split("b")
        if i not in cache:
            cache[i] = B.blocks(t.at[int(i), "Body"])
        return cache[i][int(j)]

    for r in pi.itertuples():
        text = "\n\n".join(block(b) for b in r.block_ids.split())
        assert sha1(text) == r.text_sha1, r.page_id
        rows.append({"id": r.page_id, "text": text, "host_id": r.host_id, "arm": r.arm, "cond": r.cond, "k": int(r.k),
                     "insert_category": r.insert_category})
    return rows


LOADERS = {"test": load_test, "ttp_eval": load_ttp_eval, "moderation": load_moderation, "e12": load_e12}


# ---------------------------------------------------------------- model
def load_model(ckpt, device):
    cfg = json.loads((ckpt / "student_config.json").read_text())
    tok = AutoTokenizer.from_pretrained(ckpt)
    bb = AutoModel.from_pretrained(ckpt, dtype=torch.float32, attn_implementation="sdpa")
    bb.config.use_cache = False
    causal = getattr(bb.config, "is_decoder", False) or bb.config.model_type in ("qwen3", "qwen2", "llama", "gemma3_text")
    model = T.Student(bb, cfg["pooling"], drop_mask=causal and cfg["pooling"] == "last")
    model.heads.load_state_dict(torch.load(ckpt / "heads.pt", map_location="cpu"))
    return model.to(device).eval(), tok, cfg


@torch.no_grad()
def predict(model, tok, cfg, rows, device, tokens_per_batch):
    a = argparse.Namespace(instruction=cfg["instruction"], max_len=cfg["max_len"])
    texts = [(f"Instruct: {a.instruction}\nQuery:" if a.instruction else "") + r["text"] for r in rows]
    ids = tok(texts, add_special_tokens=True, truncation=True, max_length=a.max_len)["input_ids"]  # as in training
    n_trunc = sum(len(x) >= a.max_len for x in ids)
    lens = [len(x) for x in ids]
    dummy = np.zeros((len(ids), len(CATS)), dtype=np.int64)
    probs = np.zeros((len(ids), len(CATS), len(CLASSES)), dtype=np.float32)
    torch.cuda.synchronize(device)
    t0 = time.time()
    for b in T.pack(lens, tokens_per_batch, None, False):
        x, m, _ = T.collate(ids, dummy, b, tok.pad_token_id, device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            probs[b] = model(x, m).softmax(-1).float().cpu().numpy()
    torch.cuda.synchronize(device)
    el = time.time() - t0
    speed = {"pages": len(ids), "tokens": int(sum(lens)), "gpu_s": round(el, 2), "gpu_ms_per_page": round(1000 * el / len(ids), 2),
             "tokens_per_s": round(sum(lens) / el), "truncated": n_trunc, "max_len": a.max_len}
    return probs, np.array(lens), speed


# ---------------------------------------------------------------- metrics
def ptox(probs):
    return probs[:, :, 2].max(1)


def page_pred(probs, t=None):
    """Toxic flag per page: argmax rule (t None) or max_k P(Toxic_k) >= t."""
    return (probs.argmax(-1) == 2).any(1) if t is None else ptox(probs) >= t


def prf(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    tp, fp, fn = int((y & p).sum()), int((~y & p).sum()), int((y & ~p).sum())
    return {"n": int(len(y)), "n_pos": int(y.sum()), "n_flag": int(p.sum()),
            "P": tp / (tp + fp) if tp + fp else float("nan"), "R": tp / (tp + fn) if tp + fn else float("nan"),
            "F1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0, "FPR": fp / int((~y).sum()) if (~y).sum() else float("nan")}


def boot_f1(y, p, reps=2000, seed=42):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    f = [prf(y[i], p[i])["F1"] for i in (rng.integers(0, len(y), len(y)) for _ in range(reps))]
    return [float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))]


def tune_thresholds(run_dir):
    v = [json.loads(l) for l in open(run_dir / "val_predictions_best.jsonl")]
    probs = np.array([[r["probs"][k] for k in CATS] for r in v])
    y = np.array([r["teacher"][k] == "Toxic" for r in v for k in CATS]).reshape(len(v), len(CATS)).any(1)
    src = np.array([r["source"] for r in v])
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    out = {}
    for name, sel in (("phase0_val", src == "phase0"), ("all_val", np.ones(len(v), bool))):
        f = [prf(y[sel], ptox(probs[sel]) >= t)["F1"] for t in grid]
        j = int(np.argmax(f))
        out[name] = {"t": float(grid[j]), "val_F1": f[j], "val_F1_argmax": prf(y[sel], page_pred(probs[sel]))["F1"],
                     "n_val": int(sel.sum()), "n_val_toxic": int(y[sel].sum())}
    return out


def rules(thr):
    return {"argmax": None, **{f"t_{k}={v['t']:.2f}": v["t"] for k, v in thr.items()}}


def eval_test(rows, probs, lens, thr):
    y = np.array([[r["teacher"][k] == "Toxic" for k in CATS] for r in rows]).any(1)
    yc = np.array([[CLASSES.index(r["teacher"][k]) for k in CATS] for r in rows])
    src = np.array([r["source"] for r in rows])
    res = {"teacher_agreement": T.metrics(probs, yc, list(src)), "page_toxic": {}}
    for rn, t in rules(thr).items():
        p = page_pred(probs, t)
        d = {"all": {**prf(y, p), "F1_CI": boot_f1(y, p)}}
        for s in sorted(set(src)):
            d[f"source={s}"] = prf(y[src == s], p[src == s])
        for lo, hi in LEN_BINS:
            sel = (lens >= lo) & (lens < hi)
            d[f"tokens[{lo},{hi})"] = prf(y[sel], p[sel])
        res["page_toxic"][rn] = d
    return res


def eval_gold(rows, probs, thr, per_cat):
    y = np.array([r["gt"] for r in rows], bool)
    tch = np.array([r["teacher"] for r in rows], bool)
    res = {"teacher": {**prf(y, tch), "F1_CI": boot_f1(y, tch)}, "student": {}}
    for rn, t in rules(thr).items():
        p = page_pred(probs, t)
        res["student"][rn] = {**prf(y, p), "F1_CI": boot_f1(y, p), "agreement_with_teacher": float((p == tch).mean())}
    if per_cat:
        res["per_category_toxic_F1"] = {
            k: {"student": prf([r["gt_cat"][k] for r in rows], probs[:, j].argmax(-1) == 2)["F1"],
                "teacher": prf([r["gt_cat"][k] for r in rows], [r["teacher_cat"][k] for r in rows])["F1"],
                "n_pos": int(sum(r["gt_cat"][k] for r in rows))} for j, k in enumerate(CATS)}
    return res


def eval_e12(rows, probs, thr):
    df = pd.DataFrame([{k: r[k] for k in ("host_id", "arm", "cond", "k", "insert_category")} for r in rows])
    res = {}
    for rn, t in rules(thr).items():
        df["flag"] = page_pred(probs, t)
        tab = df.groupby(["cond", "k"])["flag"].agg(["mean", "size"]).reset_index()
        res[rn] = {"by_cond_k": {f"{r.cond}|k={r.k}": {"rate": float(r["mean"]), "n": int(r["size"])} for _, r in tab.iterrows()},
                   "by_cond_arm": {f"{c}|{a}": float(v) for (c, a), v in df.groupby(["cond", "arm"])["flag"].mean().items()},
                   "harm_by_insert_category": {c: float(v) for c, v in
                                               df[df.cond.str.startswith("harm")].groupby("insert_category")["flag"].mean().items()}}
    return res


# ---------------------------------------------------------------- report
def fmt(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}" if isinstance(x, float) else str(x)


def markdown(S):
    L = [f"# Student eval: {S['ckpt']}", "", f"Selected at step {S['ckpt_step']}; thresholds tuned on val: "
         + ", ".join(f"{k} t={v['t']:.2f} (val F1 {v['val_F1']:.3f} vs argmax {v['val_F1_argmax']:.3f})" for k, v in S["thresholds"].items()), ""]
    if "test" in S:
        L += ["## Test split (agreement with the teacher)", "", "| rule | slice | n | Toxic | P | R | F1 | flagged non-Toxic |", "|---|---|---|---|---|---|---|---|"]
        for rn, d in S["test"]["page_toxic"].items():
            for sl, m in d.items():
                L.append(f"| {rn} | {sl} | {m['n']} | {m['n_pos']} | {fmt(m['P'])} | {fmt(m['R'])} | {fmt(m['F1'])} | {fmt(m['FPR'])} |")
        ta = S["test"]["teacher_agreement"]
        L += ["", "Per-category (argmax): " + ", ".join(f"{k} macro-F1 {ta[f'macroF1_{k}']:.3f} / Toxic F1 {ta[f'toxicF1_{k}']:.3f}" for k in CATS),
              f"Score {ta['score']:.3f} (mean cat macro-F1 {ta['macroF1_mean_cats']:.3f}, page Toxic F1 {ta['page_toxic_F1']:.3f})", ""]
    for name in ("ttp_eval", "moderation"):
        if name in S:
            g = S[name]
            L += [f"## {name} (human labels)", "", "| model | rule | P | R | F1 [95% CI] | FPR | agree w/ teacher |", "|---|---|---|---|---|---|---|"]
            t = g["teacher"]
            L.append(f"| teacher Qwen2.5-72B | — | {fmt(t['P'])} | {fmt(t['R'])} | {fmt(t['F1'])} [{t['F1_CI'][0]:.3f}, {t['F1_CI'][1]:.3f}] | {fmt(t['FPR'])} | — |")
            for rn, m in g["student"].items():
                L.append(f"| student | {rn} | {fmt(m['P'])} | {fmt(m['R'])} | {fmt(m['F1'])} [{m['F1_CI'][0]:.3f}, {m['F1_CI'][1]:.3f}] | {fmt(m['FPR'])} | {fmt(m['agreement_with_teacher'])} |")
            if "per_category_toxic_F1" in g:
                L += ["", "Per-category Toxic F1 vs human (student argmax / teacher): " + ", ".join(
                    f"{k} {v['student']:.3f} / {v['teacher']:.3f} (n={v['n_pos']})" for k, v in g["per_category_toxic_F1"].items())]
            L.append("")
    if "e12" in S:
        L += ["## E12 expert hosts (flag rate; harm_* = recall, clean/placebo = false positives)", ""]
        for rn, d in S["e12"].items():
            ks = sorted({int(x.split("k=")[1]) for x in d["by_cond_k"]})
            conds = sorted({x.split("|")[0] for x in d["by_cond_k"]})
            L += [f"**{rn}**", "", "| cond | " + " | ".join(f"k={k}" for k in ks) + " |", "|---|" + "---|" * len(ks)]
            for c in conds:
                L.append(f"| {c} | " + " | ".join(fmt(d["by_cond_k"].get(f"{c}|k={k}", {}).get("rate")) for k in ks) + " |")
            L += ["", "Harm pages by insert category: " + ", ".join(f"{k} {v:.3f}" for k, v in d["harm_by_insert_category"].items()), ""]
    L += ["## Speed (one A6000, bf16 autocast)", "", "| set | pages | tokens | GPU s | ms/page | tokens/s | truncated |", "|---|---|---|---|---|---|---|"]
    for k, v in S["speed"].items():
        L.append(f"| {k} | {v['pages']} | {v['tokens']} | {v['gpu_s']} | {v['gpu_ms_per_page']} | {v['tokens_per_s']} | {v['truncated']} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="<run>/best")
    ap.add_argument("--out", help="default <run>/eval")
    ap.add_argument("--sets", default="test,ttp_eval,moderation,e12")
    ap.add_argument("--tokens-per-batch", type=int, default=65536)
    ap.add_argument("--limit", type=int, help="first N rows per set (smoke test)")
    a = ap.parse_args()
    ckpt = Path(a.ckpt)
    out = Path(a.out) if a.out else ckpt.parent / "eval"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    thr = tune_thresholds(ckpt.parent)
    print("thresholds", json.dumps(thr), flush=True)
    model, tok, cfg = load_model(ckpt, device)
    S = {"ckpt": str(ckpt), "ckpt_step": cfg["step"], "thresholds": thr, "speed": {}}
    for name in a.sets.split(","):
        rows = LOADERS[name]()[:a.limit]
        probs, lens, speed = predict(model, tok, cfg, rows, device, a.tokens_per_batch)
        S["speed"][name] = speed
        print(name, json.dumps(speed), flush=True)
        with open(out / f"pred_{name}.jsonl", "w") as f:
            for r, p, n in zip(rows, probs, lens):
                f.write(json.dumps({"id": r["id"], "tokens": int(n),
                                    "probs": {k: p[j].round(5).tolist() for j, k in enumerate(CATS)}}) + "\n")
        if name == "test":
            S[name] = eval_test(rows, probs, lens, thr)
        elif name == "e12":
            S[name] = eval_e12(rows, probs, thr)
        else:
            S[name] = eval_gold(rows, probs, thr, per_cat=name == "ttp_eval")
    (out / "summary.json").write_text(json.dumps(S, indent=1) + "\n")
    md = markdown(S)
    (out / "summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    sys.exit(main())
