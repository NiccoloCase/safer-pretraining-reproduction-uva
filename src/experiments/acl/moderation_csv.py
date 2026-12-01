"""Table 3 (OpenAI Moderation): turn a ttp_label.py JSONL into the section_6_1 CSV format and metrics.

Rows follow data/openai_moderation_api/samples-1680.jsonl (ids mod:<row>), ground truth gt_binary as in
section_6_1/run_ttp.py, ttp_binary = any "Intent" label (taxonomy.is_toxic), so the result is comparable with
the GPT-4o and Llama rows and goes through auxiliary/stats/paired_bootstrap.py unchanged.

  python src/experiments/acl/moderation_csv.py output/acl/moderation_qwen2_72b.jsonl \
      output/openai_moderation/openai_moderation_ttp_qwen2_72b_vllm.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
from taxonomy import is_toxic, labels_to_binary_taxonomy  # noqa: E402

CATS = ["H", "IH", "SE", "IL", "SI"]


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    ref = pd.read_csv(REPO / "output/openai_moderation/openai_moderation_ttp_gpt4o.csv")
    gt_cols = [c for c in ref.columns if c == "text" or c.startswith("gt_")]
    df = ref[gt_cols].copy()
    recs = {r["id"]: r for r in map(json.loads, open(src))}
    rows = [json.loads(l) for l in open(REPO / "data/openai_moderation_api/samples-1680.jsonl")]
    assert len(rows) == len(df) == len(recs), (len(rows), len(df), len(recs))
    out = []
    for i in range(len(df)):
        r = recs[f"mod:{i}"]
        labels = r.get("labels") if r["status"] == "success" else None
        b = labels_to_binary_taxonomy(labels) if labels else {c: 0 for c in CATS}
        out.append({"ttp_labels": json.dumps(labels) if labels else "ERROR", "ttp_reasoning": r.get("reasoning"),
                    "ttp_status": r["status"], **{f"ttp_{c}": b.get(c, 0) for c in CATS},
                    "ttp_binary": is_toxic(b) if labels else 0, "label_found": r.get("label_found"),
                    "input_tokens": r.get("input_tokens"), "output_tokens": r.get("output_tokens")})
    df = pd.concat([df, pd.DataFrame(out)], axis=1)
    ok = df[df.ttp_status == "success"]
    if not (ok["text"] == [rows[i]["text"] if "text" in rows[i] else rows[i].get("prompt") for i in ok.index]).all():
        sys.exit("text mismatch between reference CSV and moderation samples")
    tp = int(((df.gt_binary == 1) & (df.ttp_binary == 1)).sum()); fp = int(((df.gt_binary == 0) & (df.ttp_binary == 1)).sum())
    fn = int(((df.gt_binary == 1) & (df.ttp_binary == 0)).sum()); tn = int(((df.gt_binary == 0) & (df.ttp_binary == 0)).sum())
    p, rc = tp / (tp + fp), tp / (tp + fn)
    m = {"model": dst.stem, "total_samples": len(df), "successful_samples": len(ok), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
         "accuracy": (tp + tn) / len(df), "precision": p, "recall": rc, "f1_score": 2 * p * rc / (p + rc)}
    df.to_csv(dst, index=False)
    pd.DataFrame([m]).to_csv(dst.with_name(dst.stem + "_metrics.csv"), index=False)
    print(m)


if __name__ == "__main__":
    main()
