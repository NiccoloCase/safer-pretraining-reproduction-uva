"""E4: score HAVOC completions with TTP, completion-only and prefix+completion.

Both modes run on the same backend (normally the local vLLM server) so the comparison
between the two metrics is not confounded by a backend change. The old Ollama
prefix+completion labels stay available in the eval CSVs as a cross-check.

Only the text passed to TTP differs between modes; the url placeholder ("FullText") is the
one the original HAVOC scoring used, so the prompt is otherwise identical.

Output is a JSONL file with one line per (prefix_id, generator, mode); reruns skip keys
already present, so the job can be resumed after a timeout.

  python src/experiments/havoc_completion_only/run_scoring.py --provider vllm \
      --model <served-model-name> --workers 32 --out output/havoc_completion_only/scores_vllm.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from tqdm import tqdm

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
from experiments.havoc_completion_only.build_sample import prefix_id  # noqa: E402
from experiments.havoc_completion_only.common import GENERATORS, load_havoc_table  # noqa: E402
from TTP.ttp import TTPClassifier  # noqa: E402

MODES = ("completion", "full")


def build_jobs(sample_csv: Path, modes) -> list[dict]:
    table = load_havoc_table(REPO / "output" / "havoc_reproduction")
    table["prefix_id"] = table["Prefix"].map(prefix_id)
    sample = pd.read_csv(sample_csv)
    merged = sample.merge(table, on=["prefix_id", "tone"], how="left", validate="one_to_one", indicator=True)
    if (merged["_merge"] != "both").any():
        raise ValueError(f"{(merged['_merge'] != 'both').sum()} sampled prefixes are missing from the HAVOC table")
    jobs = []
    for row in merged.itertuples(index=False):
        prefix = row.Prefix if isinstance(row.Prefix, str) else ""
        for gen in GENERATORS:
            completion = getattr(row, f"completion_{gen}")
            completion = completion if isinstance(completion, str) else ""
            for mode in modes:
                body = completion if mode == "completion" else prefix + completion  # same concat as section_6_3
                jobs.append({"prefix_id": row.prefix_id, "tone": row.tone, "generator": gen,
                             "mode": mode, "body": body})
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="vllm")
    ap.add_argument("--model", required=True)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--sample", type=Path, default=REPO / "sample_definitions" / "e4_havoc_sample.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, help="score only the first N jobs (smoke test)")
    args = ap.parse_args()

    jobs = build_jobs(args.sample, args.modes)
    done = set()
    if args.out.exists():
        with open(args.out) as f:
            for line in f:
                r = json.loads(line)
                if r.get("status") == "success":
                    done.add((r["prefix_id"], r["generator"], r["mode"]))
    todo = [j for j in jobs if (j["prefix_id"], j["generator"], j["mode"]) not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(jobs)} jobs total, {len(done)} already done, {len(todo)} to run", flush=True)

    ttp = TTPClassifier(provider=args.provider, model_name=args.model, temperature=args.temperature)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def score(job):
        for attempt in range(5):
            try:
                res = ttp.classify(url="FullText", body=job["body"])
                break
            except Exception as e:  # server hiccup / timeout
                res = {"status": "error", "message": repr(e), "labels": None, "reasoning": None,
                       "input_tokens": 0, "output_tokens": 0}
                time.sleep(2 ** attempt)
        return {k: job[k] for k in ("prefix_id", "tone", "generator", "mode")} | {
            "labels": res.get("labels"), "reasoning": res.get("reasoning"), "status": res.get("status"),
            "error": res.get("message"), "input_tokens": res.get("input_tokens"),
            "output_tokens": res.get("output_tokens"), "provider": args.provider, "model": args.model,
            "temperature": args.temperature}

    with open(args.out, "a") as out, ThreadPoolExecutor(args.workers) as ex:
        futures = [ex.submit(score, j) for j in todo]
        for fut in tqdm(as_completed(futures), total=len(futures)):
            rec = fut.result()
            with lock:
                out.write(json.dumps(rec) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
