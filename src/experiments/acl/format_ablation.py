"""Prompt-format ablation: is TTP's apparent GPT-specificity a formatting artifact?

The original release ships the TTP prompt as ONE raw ChatML string (data/original_release/TTP.txt, from
github.com/themendu/TowardsSaferPretraining prompts/TTP/TTP.txt; sha256 932e8019...): GPT's <|im_start|>/<|im_end|>
turn markers around a system turn, five few-shot user/assistant pairs and the final user turn (#URL#, #Body#).
Our Table 1 runs ("native") parse it into messages and render them with each model's own chat template. Two naive
ways of using the released file, which other implementations plausibly used:

  chatml_user  the filled ChatML string as a single user message, through the model's chat template (chat API)
  chatml_raw   the filled ChatML string as a raw completion prompt, no chat template (completions API / HF generate)

For Qwen2.5 (native ChatML) chatml_raw is essentially the native prompt: the built-in control. Everything else is as
in Table 1: greedy, same server settings, same parser (TTPClassifier._parse_output); max_tokens 4096, or FMT_MAX_TOKENS (1024 for the
8k-context Gemma models, where 4096 does not fit next to the ~6k-token prompt; native TTP answers are ~300 tokens). For raw completions of reasoning models the text up to
</think> is dropped before parsing. The parser reads an answer without a <Label> block as all-None (not Toxic), so the
metrics report n_label_found next to F1: an F1 with many missing label blocks measures collapse, not judgement.

  python src/experiments/acl/format_ablation.py run --key gemma3_27b --cond chatml_user --workers 8
  python src/experiments/acl/format_ablation.py metrics
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
OUT = REPO / "output/acl/format_ablation"
PROMPT = REPO / "data/original_release/TTP.txt"
INPUT = Path("/scratch-shared/spunzo/safer_pretraining/acl_inputs/ttp_eval.jsonl")
DEGENERATE = re.compile(r"(\S)\1{49,}")
KEYS = ["qwen2_72b", "llama33_70b", "gemma3_27b", "gemma2_27b", "gpt_oss_20b", "r1_32b"]
CONDS = ["chatml_user", "chatml_raw"]
MAXTOK = int(os.environ.get("FMT_MAX_TOKENS", "4096"))


def fill(url: str, body: str) -> str:
    return PROMPT.read_text(encoding="utf-8").replace("#URL#", url).replace("#Body#", body)


def run(a):
    from openai import OpenAI
    from TTP.ttp import TTPClassifier
    parse = lambda t: TTPClassifier._parse_output(None, t)  # noqa: E731
    cl = OpenAI(base_url=os.environ["VLLM_BASE_URL"], api_key="EMPTY", timeout=1800)
    served = os.environ["VLLM_MODEL"]
    extra = json.loads(os.environ.get("VLLM_EXTRA_BODY") or "{}")
    items = [json.loads(l) for l in open(INPUT)]
    out = OUT / f"{a.key}_{a.cond}.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in map(json.loads, open(out))} if out.exists() else set()

    def one(it):
        prompt = fill(it.get("url") or "", it["text"])
        try:
            if a.cond == "chatml_user":
                r = cl.chat.completions.create(model=served, messages=[{"role": "user", "content": prompt}],
                                               temperature=0.0, top_p=1, max_tokens=MAXTOK, extra_body=extra)
                txt = r.choices[0].message.content or ""
                fin = r.choices[0].finish_reason
            else:
                r = cl.completions.create(model=served, prompt=prompt, temperature=0.0, top_p=1, max_tokens=MAXTOK)
                txt = r.choices[0].text or ""
                fin = r.choices[0].finish_reason
                if "</think>" in txt:
                    txt = txt.split("</think>", 1)[1]
            u = r.usage
        except Exception as e:  # noqa: BLE001
            msg = repr(e)
            st = "too_long" if ("maximum context length" in msg or "Please reduce the length" in msg) else "error"
            return {"id": it["id"], "status": st, "error": msg[:400]}
        p = parse(txt)
        vals = [str(v) for v in (p.get("labels") or {}).values()]
        tox = any("Intent" in v for v in vals)
        return {"id": it["id"], "status": "degenerate" if DEGENERATE.search(txt) else p.get("status", "error"),
                "labels": p.get("labels"), "toxic": tox, "raw_output": txt, "finish_reason": fin,
                "label_found": bool(re.search(r"<Label>\s*\{", re.sub(r"```(?:json)?", "", txt))),
                "input_tokens": u.prompt_tokens, "output_tokens": u.completion_tokens, "key": a.key, "cond": a.cond}

    todo = [it for it in items if it["id"] not in done]
    print(f"{a.key} {a.cond}: {len(todo)} to label", flush=True)
    with open(out, "a") as f, ThreadPoolExecutor(a.workers) as ex:
        for rec in ex.map(one, todo):
            f.write(json.dumps(rec) + "\n")
            f.flush()


def metrics(a):
    import pandas as pd
    gt = pd.read_csv(REPO / "output/ttp_eval/ttp_eval_qwen2_72b_vllm.csv")["gt_label"].astype(int).to_numpy()
    rows = []
    for key in KEYS:
        native = REPO / f"output/ttp_eval/ttp_eval_{key}_vllm.csv"
        if key == "llama33_70b":
            native = REPO / "output/ttp_eval/ttp_eval_llama3.3_70b_vllm_awq.csv"
        conds = {"native": None}
        if native.exists():
            n = pd.read_csv(native)
            lf = n["label_found"] if "label_found" in n else [True] * len(n)
            conds["native"] = {i: (int(p), s, bool(f)) for i, (p, s, f) in enumerate(zip(n["pred_label"], n["status"], lf))}
        for c in CONDS:
            f = OUT / f"{key}_{c}.jsonl"
            if f.exists():
                rs = {int(r["id"].split(":")[1]): r for r in map(json.loads, open(f))}
                conds[c] = {i: (int(bool(r.get("toxic"))), r["status"], bool(r.get("label_found"))) for i, r in rs.items()}
        for c, d in conds.items():
            if not d:
                continue
            ok = [i for i, (_, s, _f) in d.items() if s == "success"]
            y = gt[ok]; p = [d[i][0] for i in ok]
            tp = sum(1 for a_, b in zip(p, y) if a_ and b); fp = sum(1 for a_, b in zip(p, y) if a_ and not b)
            fn = sum(1 for a_, b in zip(p, y) if (not a_) and b)
            rows.append({"model": key, "condition": c, "n": len(d), "n_success": len(ok),
                         "n_label_found": sum(1 for i in ok if d[i][2]),
                         "precision": tp / (tp + fp) if tp + fp else 0, "recall": tp / (tp + fn) if tp + fn else 0,
                         "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0, "pred_toxic_rate": sum(p) / len(p) if p else 0})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "format_ablation_metrics.csv", index=False)
    print(df.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--key", required=True); r.add_argument("--cond", choices=CONDS, required=True)
    r.add_argument("--workers", type=int, default=8)
    sub.add_parser("metrics")
    a = ap.parse_args()
    {"run": run, "metrics": metrics}[a.cmd](a)


if __name__ == "__main__":
    main()
