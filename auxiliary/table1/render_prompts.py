"""Render the exact TTP prompt each Table 1 model receives, with its own chat template (CPU only).

The messages are built by the same code path the runs use (TTPClassifier -> ChatPromptTemplate ->
the OpenAI-style message list that ChatOpenAI sends to vLLM), filled with a real TTP-Eval page.
For each model: try its chat template with the system message as is; if the template rejects it,
report that and render with TTP_MERGE_SYSTEM=1 instead (system text prepended to the first user
turn). Writes the rendered prompt per model and a summary JSON.

vLLM applies the same HF chat template, except for gpt-oss, where it builds the harmony format
itself; the HF template rendered here is the harmony reference format shipped with the model.

  HF_HOME=... HF_HUB_OFFLINE=1 python auxiliary/table1/render_prompts.py --out output/ttp_eval/table1_vllm/prompts
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

ROLE = {"system": "system", "human": "user", "ai": "assistant"}


def ttp_messages(merge_system: bool, url: str, body: str) -> list[dict]:
    os.environ["TTP_MERGE_SYSTEM"] = "1" if merge_system else "0"
    import TTP.ttp as ttp_mod
    importlib.reload(ttp_mod)
    clf = ttp_mod.TTPClassifier(provider="vllm", model_name="render-only")
    msgs = clf.prompt_template.format_messages(url=url, body=body)
    return [{"role": ROLE[m.type], "content": m.content} for m in msgs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO / "jobs" / "table1_models.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import pandas as pd
    from transformers import AutoTokenizer
    page = pd.read_csv(REPO / "data" / "TTP-Eval" / "TTPEval.tsv", sep="\t").iloc[0]
    url, body = str(page["URL"]), str(page["Body"])

    cfg = json.loads(args.config.read_text())["models"]
    summary_path = args.out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}  # keep other models' audits
    for key, m in cfg.items():
        if args.only and key not in args.only:
            continue
        try:
            tok = AutoTokenizer.from_pretrained(m["repo"], revision=m["revision"])
        except Exception as e:
            summary[key] = {"error": f"tokenizer not available: {e!r}"[:300]}
            print(key, summary[key], flush=True)
            continue
        res = {"repo": m["repo"], "revision": m["revision"], "has_chat_template": tok.chat_template is not None}
        for merge in (False, True):
            msgs = ttp_messages(merge, url, body)
            try:
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception as e:
                res[f"merge_{merge}"] = f"template error: {e!r}"[:300]
                continue
            n_tok = len(tok(text, add_special_tokens=False)["input_ids"])
            res[f"merge_{merge}"] = {"chars": len(text), "tokens": n_tok}
            (args.out / f"{key}{'_merged' if merge else ''}.txt").write_text(text)
        res["needs_merge"] = not isinstance(res.get("merge_False"), dict)
        res["system_text_kept"] = isinstance(res.get("merge_False"), dict) and \
            ttp_messages(False, url, body)[0]["content"][:200] in (args.out / f"{key}.txt").read_text()
        summary[key] = res
        print(key, json.dumps(res), flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
