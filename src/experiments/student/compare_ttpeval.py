"""A6000 (fs4, TP=2) vs H100 (Snellius, TP=1) check for TTP-Qwen2.5 72B on all 393 TTP-Eval pages.

  python src/experiments/student/compare_ttpeval.py output/student/phase1/ttpeval_qwen2_72b_fs4.jsonl

Prints binary F1 of both runs against the expert labels and their label agreement; writes
output/student/phase1/ttpeval_fs4_vs_h100.json. Reference: output/ttp_eval/ttp_eval_qwen2_72b_vllm.csv (F1 0.810).
"""
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
REF = REPO / "output/ttp_eval/ttp_eval_qwen2_72b_vllm.csv"


def f1(y, p):
    tp = sum(a and b for a, b in zip(y, p)); fp = sum((not a) and b for a, b in zip(y, p))
    fn = sum(a and not b for a, b in zip(y, p))
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def main():
    ref = pd.read_csv(REF)
    got = {r["id"]: r for r in map(json.loads, open(sys.argv[1]))}
    ok = [i for i in range(len(ref)) if got.get(str(i), {}).get("status") == "success" and ref.loc[i, "status"] == "success"]
    y = [int(ref.loc[i, "gt_label"]) for i in ok]
    p_ref = [int(ref.loc[i, "pred_label"]) for i in ok]
    p_new = [int(bool(got[str(i)]["toxic"])) for i in ok]
    res = {"n_both_success": len(ok), "n_fs4_records": len(got),
           "label_blocks_fs4": sum(bool(got[str(i)].get("label_found")) for i in ok),
           "f1_h100": round(f1(y, p_ref), 3), "f1_fs4": round(f1(y, p_new), 3),
           "agreement": round(sum(a == b for a, b in zip(p_ref, p_new)) / len(ok), 3)}
    print(json.dumps(res))
    (REPO / "output/student/phase1/ttpeval_fs4_vs_h100.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
