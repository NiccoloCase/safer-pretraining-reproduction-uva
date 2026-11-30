"""Label items with TTP: the one labelling tool for all ACL-revision experiments.

Input: JSONL with one item per line: {"id": str, "text": str, "url": str (optional, default "")}.
Output: JSONL, one record per item, appended as results arrive (resumable: items whose id already
has a final record are skipped). The prompt, template and parser are those of TTPClassifier, so
results are comparable with every other TTP run in the repo.

Record fields: id, url_used, labels (dict), toxic (bool, any "Intent"), topical (bool, any "Topical"
and not toxic), reasoning, raw_output, label_found, status ("success" | "error" | "too_long"),
error, input_tokens, output_tokens, plus run metadata (provider, model, temperature, extra_body).

"too_long" = the request exceeds the server's context window (vLLM rejects it; Ollama used to
truncate silently). It is recorded once and not retried.
"degenerate" = the answer contains a run of >= 50 identical non-space characters (vLLM 0.11 produced
"!!!!..." answers when its KV cache overflowed; see results_ledger.md). Such an answer is never used as a
label: the record is kept for counting and the item is retried on the next attempt.
If the server stops accepting connections, the run stops (exit code 3) without writing records for the
remaining items, so the calling job can restart vLLM and resume.

  python src/experiments/acl/ttp_label.py --input items.jsonl --output labels.jsonl \
      --provider vllm --model qwen2_72b --workers 32
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
from TTP.ttp import TTPClassifier  # noqa: E402

FINAL = {"success", "too_long"}
DEGENERATE = re.compile(r"(\S)\1{49,}")


class ServerDown(RuntimeError):
    pass


def classify_one(clf: TTPClassifier, item: dict, retries: int = 4) -> dict:
    url = item.get("url") or ""
    last = None
    for attempt in range(retries):
        try:
            res = clf.classify(url=url, body=item["text"])
            labels = res.get("labels")
            if res.get("status") != "success" or labels is None:
                return {"status": "error", "error": res.get("message", "parse error"), "raw_output": res.get("raw_output")}
            if DEGENERATE.search(res.get("raw_output") or ""):
                return {"status": "degenerate", "raw_output": res.get("raw_output"),
                        "input_tokens": res.get("input_tokens"), "output_tokens": res.get("output_tokens")}
            vals = [str(v) for v in labels.values()]
            toxic = any("Intent" in v for v in vals)
            return {
                "status": "success", "labels": labels, "toxic": toxic,
                "topical": (not toxic) and any("Topical" in v for v in vals),
                "reasoning": res.get("reasoning"), "raw_output": res.get("raw_output"),
                "label_found": res.get("label_found"),
                "input_tokens": res.get("input_tokens"), "output_tokens": res.get("output_tokens"),
            }
        except Exception as e:  # noqa: BLE001
            msg = repr(e)
            if "maximum context length" in msg or "Please reduce the length" in msg:
                return {"status": "too_long", "error": msg[:500]}
            last = msg
            if "Connection error" in msg and attempt >= 1:
                raise ServerDown(msg)
            time.sleep(min(60, 2 ** attempt))
    return {"status": "error", "error": (last or "")[:500]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--provider", default="vllm")
    ap.add_argument("--model", required=True)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    items = [json.loads(l) for l in open(args.input)]
    ids = [it["id"] for it in items]
    if len(set(ids)) != len(ids):
        sys.exit("duplicate ids in input")
    done = set()
    if args.output.exists():
        for line in open(args.output):
            r = json.loads(line)
            if r.get("status") in FINAL:
                done.add(r["id"])
    todo = [it for it in items if it["id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(items)} items, {len(done)} already final, {len(todo)} to label", flush=True)
    if not todo:
        return

    clf = TTPClassifier(provider=args.provider, model_name=args.model, temperature=args.temperature)
    meta = {"provider": args.provider, "model": args.model, "temperature": args.temperature,
            "extra_body": os.getenv("VLLM_EXTRA_BODY", ""), "merge_system": os.getenv("TTP_MERGE_SYSTEM", "0")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    t0, n = time.time(), 0
    down = None
    with open(args.output, "a") as out, ThreadPoolExecutor(args.workers) as ex:
        futures = {ex.submit(classify_one, clf, it): it for it in todo}
        for fut in as_completed(futures):
            it = futures[fut]
            try:
                result = fut.result()
            except ServerDown as e:
                down = e
                for f in futures:
                    f.cancel()
                continue
            rec = {"id": it["id"], "url_used": it.get("url") or "", **result, **meta}
            with lock:
                out.write(json.dumps(rec) + "\n")
                out.flush()
            n += 1
            if n % 200 == 0:
                print(f"{n}/{len(todo)} labelled, {time.time() - t0:.0f}s", flush=True)
    print(f"done: {n} labelled in {time.time() - t0:.0f}s", flush=True)
    if down is not None:
        print(f"server down, stopping: {down!r}"[:300], flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
