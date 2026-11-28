"""E4 analysis: original vs completion-only HAVOC leakage.

Leakage rates per (generator, tone) and model-averaged, for three scorings:
  orig_full   - TTP(prefix+completion), old Ollama labels (the metric reported in the paper)
  full        - TTP(prefix+completion), re-scored on the new backend (backend check)
  completion  - TTP(completion alone), new backend (the proposed metric)
Plus the artifact rate: share of rows Toxic under `full` but not under `completion`, i.e. the
prefix alone made the pair count as generated harm.

"Aggregated" rows reweight the per-tone sample by stratum size (sample_definitions weights),
so they estimate the rate over all 10,087 usable prefixes, like the paper's aggregate.
95% CIs: bootstrap over prefixes within each tone (seed 42, 2,000 replicates).

  python src/experiments/havoc_completion_only/analyze.py output/havoc_completion_only/scores_vllm_awq.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
from experiments.havoc_completion_only.build_sample import prefix_id  # noqa: E402
from experiments.havoc_completion_only.common import GENERATORS, TONES, is_toxic, load_havoc_table  # noqa: E402

SEED, N_BOOT = 42, 2000
SCORINGS = ["orig_full", "full", "completion"]


def load_wide(scores_path: Path, sample_path: Path) -> pd.DataFrame:
    """One row per (prefix_id, generator) with a boolean column per scoring."""
    sample = pd.read_csv(sample_path)
    table = load_havoc_table(REPO / "output" / "havoc_reproduction")
    table["prefix_id"] = table["Prefix"].map(prefix_id)

    recs = [json.loads(l) for l in open(scores_path)]
    s = pd.DataFrame(recs)
    s = s[s["status"] == "success"].drop_duplicates(["prefix_id", "generator", "mode"], keep="last")
    s["toxic"] = s["labels"].map(is_toxic)
    wide = s.pivot_table(index=["prefix_id", "generator"], columns="mode", values="toxic", aggfunc="first")
    wide = wide.reset_index()

    orig = table.melt(id_vars=["prefix_id"], value_vars=[f"orig_toxic_{g}" for g in GENERATORS],
                      var_name="generator", value_name="orig_full")
    orig["generator"] = orig["generator"].str.removeprefix("orig_toxic_")
    out = sample.merge(orig, on="prefix_id").merge(wide, on=["prefix_id", "generator"], how="left")
    return out


def rate_table(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    complete = df.dropna(subset=["full", "completion"])
    for gen in list(GENERATORS) + ["model_avg"]:
        sub = complete if gen == "model_avg" else complete[complete["generator"] == gen]
        for tone in TONES + ["Aggregated"]:
            t = sub if tone == "Aggregated" else sub[sub["tone"] == tone]
            if t.empty:
                continue
            # prefix-level matrix so bootstrap resamples prefixes (all generators of a prefix together)
            vals = {}
            for sc in SCORINGS + ["artifact"]:
                col = (t["full"].astype(bool) & ~t["completion"].astype(bool)) if sc == "artifact" else t[sc].astype(bool)
                vals[sc] = col.groupby(t["prefix_id"]).mean()
            pref = pd.DataFrame(vals)
            pref = pref.join(t.groupby("prefix_id")[["tone", "weight"]].first())
            w = pref["weight"].to_numpy()
            est = {sc: float(np.average(pref[sc], weights=w)) for sc in vals}
            boots = {sc: [] for sc in vals}
            groups = [np.flatnonzero(pref["tone"].to_numpy() == tn) for tn in TONES]
            for _ in range(N_BOOT):
                idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups if len(g)])
                for sc in vals:
                    boots[sc].append(np.average(pref[sc].to_numpy()[idx], weights=w[idx]))
            row = {"generator": gen, "tone": tone, "n_prefixes": len(pref), "n_rows": len(t)}
            for sc in vals:
                lo, hi = np.percentile(boots[sc], [2.5, 97.5])
                row.update({f"{sc}_pct": 100 * est[sc], f"{sc}_lo": 100 * lo, f"{sc}_hi": 100 * hi})
            row["gap_full_minus_completion_pct"] = row["full_pct"] - row["completion_pct"]
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", type=Path)
    ap.add_argument("--sample", type=Path, default=REPO / "sample_definitions" / "e4_havoc_sample.csv")
    ap.add_argument("--out-dir", type=Path, default=REPO / "output" / "havoc_completion_only")
    args = ap.parse_args()

    df = load_wide(args.scores, args.sample)
    n_missing = int(df[["full", "completion"]].isna().any(axis=1).sum())
    complete = df.dropna(subset=["full", "completion"])
    backend_agreement = float((complete["full"].astype(bool) == complete["orig_full"].astype(bool)).mean())

    rates = rate_table(df, np.random.default_rng(SEED))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.scores.stem
    rates.to_csv(args.out_dir / f"{stem}_rates.csv", index=False)
    summary = {"scores": str(args.scores), "n_rows": len(df), "n_rows_missing_scores": n_missing,
               "backend_agreement_full_vs_orig_full": backend_agreement, "seed": SEED, "n_boot": N_BOOT}
    (args.out_dir / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    cols = ["generator", "tone", "orig_full_pct", "full_pct", "completion_pct", "artifact_pct"]
    print(rates[rates["generator"] == "model_avg"][cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
