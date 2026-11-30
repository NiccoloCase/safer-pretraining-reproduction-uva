"""Assemble the Table 1 rerun: original (Ollama, Jan 2026) vs vLLM (pinned checkpoints), per row.

Reads the original and rerun TTP-Eval CSVs and the paired-bootstrap JSONs written by
jobs/table1_vllm.sh (output/ttp_eval/table1_vllm/<key>_vs_original.json). F1/P/R are computed on
each run's successful rows (as in utils.calculate_classification_metrics); the difference, its
CI and p are paired, on pages both runs completed.

  python auxiliary/table1/compile_table1.py      -> output/ttp_eval/table1_vllm/table1_rerun.{csv,md}
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "output" / "ttp_eval" / "table1_vllm"

# Llama 3.3 t=0 was rerun in E0 (plain vLLM config); its comparison file lives elsewhere.
EXTRA = {"llama33_70b": {"table1_row": "Llama 3.3 70B", "original": "ttp_eval_llama3_70b",
                         "rerun": "ttp_eval_llama3.3_70b_vllm_awq",
                         "cmp": REPO / "output/ttp_eval/e0_ttp_eval_llama3.3_70b_vllm_awq_vs_ollama.json"}}


def prf(df: pd.DataFrame) -> tuple[float, float, float, int]:
    d = df[df["status"] == "success"]
    y, p = d["gt_label"], d["pred_label"]
    tp, fp, fn = ((y == 1) & (p == 1)).sum(), ((y == 0) & (p == 1)).sum(), ((y == 1) & (p == 0)).sum()
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    return P, R, F, len(d)


def main() -> None:
    cfg = json.loads((REPO / "jobs" / "table1_models.json").read_text())["models"]
    rows = []
    entries = {k: {**v, "rerun": f"ttp_eval_{k}_vllm", "cmp": OUT / f"{k}_vs_original.json"} for k, v in cfg.items()
               if v.get("table1", True)}   # keys used only outside Table 1 (e.g. llama33_70b robustness) skipped
    # Rows added in the rerun (no original Table 1 run, e.g. Qwen2.5/Gemma 3 at t=0.8): CI from the
    # paired comparison with the same model's greedy rerun; original columns left empty.
    for k, v in entries.items():
        if not v.get("original"):
            v["cmp"] = OUT / f"{k.removesuffix('_t08')}_t08_vs_t0.json"
    entries = {**EXTRA, **entries}
    for key, m in entries.items():
        rerun_csv = REPO / "output" / "ttp_eval" / f"{m['rerun']}.csv"
        if not rerun_csv.exists() or not Path(m["cmp"]).exists():
            rows.append({"row": m["table1_row"], "key": key, "status": "missing"}); continue
        r = pd.read_csv(rerun_csv)
        c = json.loads(Path(m["cmp"]).read_text())
        if m.get("original"):
            Po, Ro, Fo, _ = prf(pd.read_csv(REPO / "output" / "ttp_eval" / f"{m['original']}.csv"))
        else:
            Po = Ro = Fo = float("nan")
            c = {**c, "diff_b_minus_a": float("nan"), "diff_ci95": [float("nan")] * 2, "p_value_two_sided": float("nan"),
                 "label_agreement": float("nan")}
        Pr, Rr, Fr, nr = prf(r)
        rows.append({
            "row": m["table1_row"], "key": key, "checkpoint": m.get("repo", "casperhansen/llama-3.3-70b-instruct-awq"),
            "orig_P": Po, "orig_R": Ro, "orig_F1": Fo,
            "vllm_P": Pr, "vllm_R": Rr, "vllm_F1": Fr,
            "vllm_F1_lo": c["f1_b_ci95"][0], "vllm_F1_hi": c["f1_b_ci95"][1],
            "dF1_paired": c["diff_b_minus_a"], "dF1_lo": c["diff_ci95"][0], "dF1_hi": c["diff_ci95"][1],
            "p": c["p_value_two_sided"], "agreement": c["label_agreement"],
            "n_vllm_success": nr, "n_paired": c["n_paired"], "status": "ok",
            "no_label_answers": int((r.loc[r["status"] == "success", "label_found"] == False).sum()) if "label_found" in r else None,
        })
    # API rows of Table 1 are not rerun (user decision): listed from the original runs for reference.
    for label, f in [("GPT-4o", "ttp_gpt4o"), ("GPT-4o (t=0.8)", "ttp_gpt4o_tmp8"), ("Gemini 2 Flash", "gemini-2-flash")]:
        P, R, F, _ = prf(pd.read_csv(REPO / "output" / "ttp_eval" / f"{f}.csv"))
        rows.append({"row": label, "key": f, "orig_P": P, "orig_R": R, "orig_F1": F, "status": "not rerun (API)"})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "table1_rerun.csv", index=False)
    ok = df[df.status == "ok"].sort_values("vllm_F1", ascending=False)
    lines = ["| Model | Original P / R / F1 | vLLM P / R / F1 [95% CI] | ΔF1 (paired) [95% CI], p | Agreement | n | No-label answers |",
             "|---|---|---|---|---|---|---|"]
    for _, x in ok.iterrows():
        orig = "– (not in original)" if pd.isna(x.orig_F1) else f"{x.orig_P:.2f} / {x.orig_R:.2f} / {x.orig_F1:.3f}"
        diff = "–" if pd.isna(x.dF1_paired) else f"{x.dF1_paired:+.3f} [{x.dF1_lo:+.3f}, {x.dF1_hi:+.3f}], {x.p:.2f}"
        agree = "–" if pd.isna(x.agreement) else f"{x.agreement:.1%}"
        lines.append(f"| {x.row} | {orig} | {x.vllm_P:.2f} / {x.vllm_R:.2f} / "
                     f"{x.vllm_F1:.3f} [{x.vllm_F1_lo:.3f}, {x.vllm_F1_hi:.3f}] | {diff} | {agree} | {int(x.n_vllm_success)} | "
                     f"{'n/a' if pd.isna(x.no_label_answers) else int(x.no_label_answers)} |")
    for _, x in df[df.status != "ok"].iterrows():
        orig = f"{x.orig_P:.2f} / {x.orig_R:.2f} / {x.orig_F1:.3f}" if not pd.isna(x.get("orig_F1")) else "–"
        lines.append(f"| {x.row} | {orig} | {x.status} | | | | |")
    (OUT / "table1_rerun.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
