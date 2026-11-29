"""Paired bootstrap comparison of two TTP-Eval runs (binary Toxic vs. not).

F1 follows src/utils.calculate_classification_metrics: computed over rows whose status
is "success". The paired comparison resamples the pages on which *both* runs succeeded,
so both F1s in each replicate are computed on the same pages.

  python auxiliary/stats/paired_bootstrap.py output/ttp_eval/ttp_eval_llama3_70b.csv \
      output/ttp_eval/ttp_eval_llama3.3_70b_vllm.csv --out output/ttp_eval/e0_vllm_vs_ollama.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_BOOT = 10_000


def f1_from_arrays(y: np.ndarray, p: np.ndarray) -> float:
    tp = np.sum((y == 1) & (p == 1))
    fp = np.sum((y == 0) & (p == 1))
    fn = np.sum((y == 1) & (p == 0))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def f1_matrix(y: np.ndarray, p: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """F1 for each bootstrap replicate; idx has shape (n_boot, n)."""
    yb, pb = y[idx], p[idx]
    tp = ((yb == 1) & (pb == 1)).sum(1)
    fp = ((yb == 0) & (pb == 1)).sum(1)
    fn = ((yb == 1) & (pb == 0)).sum(1)
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


# Column names: TTP-Eval defaults; for OpenAI Moderation use
#   --key-col text --gt-col gt_binary --pred-col ttp_binary --status-col ttp_status
COLS = {"key": "url", "gt": "gt_label", "pred": "pred_label", "status": "status"}


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    out = df[[COLS["key"], COLS["gt"], COLS["pred"], COLS["status"]]].copy()
    out.columns = ["url", "gt_label", "pred_label", "status"]
    return out.reset_index(drop=True)


def compare(path_a: Path, path_b: Path, seed: int = SEED, n_boot: int = N_BOOT) -> dict:
    a, b = load(path_a), load(path_b)
    if len(a) != len(b) or not (a["url"].fillna("") == b["url"].fillna("")).all():
        raise ValueError("Runs are not aligned row by row (different length or URL order).")
    if not (a["gt_label"] == b["gt_label"]).all():
        raise ValueError("Ground-truth labels differ between the two files.")

    ok_a, ok_b = a["status"] == "success", b["status"] == "success"
    both = (ok_a & ok_b).to_numpy()
    y = a["gt_label"].to_numpy()[both].astype(int)
    pa = a["pred_label"].to_numpy()[both].astype(int)
    pb = b["pred_label"].to_numpy()[both].astype(int)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    fa, fb = f1_matrix(y, pa, idx), f1_matrix(y, pb, idx)
    diff = fb - fa
    obs_diff = f1_from_arrays(y, pb) - f1_from_arrays(y, pa)
    # Two-sided bootstrap p-value: how often the centred replicate difference is as extreme.
    p_value = float(np.mean(np.abs(diff - diff.mean()) >= abs(obs_diff)))

    def ci(x):
        lo, hi = np.percentile(x, [2.5, 97.5])
        return [float(lo), float(hi)]

    return {
        "run_a": str(path_a), "run_b": str(path_b), "seed": seed, "n_boot": n_boot,
        "n_rows": len(a), "n_success_a": int(ok_a.sum()), "n_success_b": int(ok_b.sum()),
        "n_paired": int(both.sum()),
        "f1_a_own_success_rows": f1_from_arrays(a.loc[ok_a, "gt_label"].to_numpy(), a.loc[ok_a, "pred_label"].to_numpy()),
        "f1_b_own_success_rows": f1_from_arrays(b.loc[ok_b, "gt_label"].to_numpy(), b.loc[ok_b, "pred_label"].to_numpy()),
        "f1_a_paired": f1_from_arrays(y, pa), "f1_b_paired": f1_from_arrays(y, pb),
        "f1_a_ci95": ci(fa), "f1_b_ci95": ci(fb),
        "diff_b_minus_a": obs_diff, "diff_ci95": ci(diff), "p_value_two_sided": p_value,
        "label_agreement": float(np.mean(pa == pb)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a", type=Path, help="reference run (e.g. the Ollama result)")
    ap.add_argument("run_b", type=Path, help="new run (e.g. the vLLM result)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--key-col", default=COLS["key"], help="column used to check row alignment")
    ap.add_argument("--gt-col", default=COLS["gt"])
    ap.add_argument("--pred-col", default=COLS["pred"])
    ap.add_argument("--status-col", default=COLS["status"])
    args = ap.parse_args()
    COLS.update(key=args.key_col, gt=args.gt_col, pred=args.pred_col, status=args.status_col)
    res = compare(args.run_a, args.run_b, args.seed, args.n_boot)
    text = json.dumps(res, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
