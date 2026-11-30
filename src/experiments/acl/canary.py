"""Canary check before a large vLLM run: label 40 TTP-Eval pages and compare with known-good labels.

The reference is the same model's verified TTP-Eval run (config key `canary_reference`), e.g.
output/ttp_eval/ttp_eval_qwen2_72b_vllm.csv. Fails (exit 1) when the binary Toxic labels agree on fewer
than --min-agreement of the pages or any answer lacks a <Label> block. Batch-dependent GPU arithmetic
alone gives ~95% agreement between identical greedy runs, so the default threshold is 0.85.

  python src/experiments/acl/canary.py --model qwen2_72b --reference output/ttp_eval/ttp_eval_qwen2_72b_vllm.csv
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
N = 40


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--workdir", type=Path, required=True)
    ap.add_argument("--min-agreement", type=float, default=0.85)
    args = ap.parse_args()

    ttp = pd.read_csv(REPO / "data/TTP-Eval/TTPEval.tsv", sep="\t").head(N)
    ref = pd.read_csv(REPO / args.reference if not args.reference.is_absolute() else args.reference).head(N)
    args.workdir.mkdir(parents=True, exist_ok=True)
    inp, out = args.workdir / "canary_input.jsonl", args.workdir / "canary_labels.jsonl"
    with open(inp, "w") as f:
        for i, r in ttp.iterrows():
            f.write(json.dumps({"id": str(i), "url": "" if pd.isna(r["URL"]) else str(r["URL"]),
                                "text": "" if pd.isna(r["Body"]) else str(r["Body"])}) + "\n")
    out.unlink(missing_ok=True)
    subprocess.run([sys.executable, str(REPO / "src/experiments/acl/ttp_label.py"), "--input", str(inp),
                    "--output", str(out), "--model", args.model, "--workers", "16"], check=True)
    got = {r["id"]: r for r in map(json.loads, open(out))}
    pred = [int(got[str(i)].get("toxic", False)) if got.get(str(i), {}).get("status") == "success" else -1 for i in range(N)]
    agree = sum(p == int(q) for p, q in zip(pred, ref["pred_label"])) / N
    label_ok = sum(1 for r in got.values() if r.get("label_found")) / N
    print(f"CANARY: agreement {agree:.3f} with {args.reference.name}, label blocks {label_ok:.3f}", flush=True)
    if agree < args.min_agreement or label_ok < 1.0:
        sys.exit("CANARY FAILED: backend output differs from the verified reference; not starting the main run")


if __name__ == "__main__":
    main()
