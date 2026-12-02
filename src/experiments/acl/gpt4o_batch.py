"""TTP with GPT-4o through the OpenAI Batch API (the only way GPT-4o is called in this revision).

Same prompt template (src/prompts/ttp.yaml, via TTPClassifier) and same parser (TTPClassifier._parse_output) as every
other TTP run; output records have the ttp_label.py format, so the E1/E2 analysis reads them like the Qwen/Llama runs.
Request body: model pinned to a dated snapshot (default gpt-4o-2024-11-20: in Dec 2026 the `gpt-4o` alias and the
2024-08-06 / 05-13 snapshots are no longer served), temperature 0, top_p 1, seed 0, no max_tokens (as the Table 1 GPT-4o
runs). Every response's system_fingerprint is kept.

Spend control: `submit` refuses a chunk if (recorded spend + estimated cost of everything submitted but not yet
collected + this chunk's estimate) would exceed --cap-usd (default 95, i.e. about EUR 90 of the EUR 100 limit).
Estimates use 4 characters per token on the request JSON (conservative for English); actual cost is recomputed from the
returned usage at batch price ($1.25 / M input, $5.00 / M output for gpt-4o-2024-11-20) and appended to the spend log
output/acl/gpt4o_batch/spend_log.csv.

  python src/experiments/acl/gpt4o_batch.py build   --input IN.jsonl --name e1 [--limit 40] [--chunk 1500]
  python src/experiments/acl/gpt4o_batch.py submit  --name e1            # submits the next unsubmitted chunk(s)
  python src/experiments/acl/gpt4o_batch.py status
  python src/experiments/acl/gpt4o_batch.py collect --name e1 --out output/acl/e1_pages_gpt4o.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
WORK = REPO / "output/acl/gpt4o_batch"
STATE = WORK / "state.json"
SPEND = WORK / "spend_log.csv"
PRICE_IN, PRICE_OUT = 1.25e-6, 5.00e-6          # batch prices, USD per token
ROLE = {"system": "system", "human": "user", "ai": "assistant"}
DEGENERATE = re.compile(r"(\S)\1{49,}")


def load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {"chunks": {}}


def save_state(s: dict) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(s, indent=1))


def client():
    import dotenv
    from openai import OpenAI
    dotenv.load_dotenv(REPO / ".env")
    return OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def template():
    import yaml
    from langchain_core.prompts import ChatPromptTemplate
    data = yaml.safe_load(open(REPO / "src/prompts/ttp.yaml", encoding="utf-8"))
    return ChatPromptTemplate.from_messages([(m["role"], m["content"]) for m in data])


def cmd_build(a):
    tpl = template()
    items = [json.loads(l) for l in open(a.input)]
    if a.limit:
        items = items[: a.limit]
    ids = [it["id"] for it in items]
    assert len(set(ids)) == len(ids), "duplicate ids"
    s = load_state()
    if any(k.startswith(a.name + "_") for k in s["chunks"]):
        sys.exit(f"chunks for '{a.name}' already exist in {STATE}; use a new --name")
    WORK.mkdir(parents=True, exist_ok=True)
    for c in range(0, len(items), a.chunk):
        key = f"{a.name}_{c // a.chunk:02d}"
        path = WORK / f"{key}.requests.jsonl"
        chars = 0
        with open(path, "w") as f:
            for it in items[c: c + a.chunk]:
                msgs = [{"role": ROLE[m.type], "content": m.content}
                        for m in tpl.format_messages(url=it.get("url") or "", body=it["text"])]
                body = {"model": a.model, "messages": msgs, "temperature": 0.0, "top_p": 1, "seed": 0}
                line = json.dumps({"custom_id": it["id"], "method": "POST", "url": "/v1/chat/completions", "body": body})
                chars += len(line)
                f.write(line + "\n")
        n = min(a.chunk, len(items) - c)
        est = chars / 4 * PRICE_IN + n * 400 * PRICE_OUT
        s["chunks"][key] = {"name": a.name, "requests": str(path.relative_to(REPO)), "n": n, "model": a.model,
                            "input": str(a.input), "est_usd": round(est, 2), "size_mb": round(path.stat().st_size / 1e6, 1)}
        print(f"{key}: {n} requests, {path.stat().st_size / 1e6:.1f} MB, est ${est:.2f}")
    save_state(s)


def spent_usd() -> float:
    if not SPEND.exists():
        return 0.0
    return sum(float(r["cost_usd"]) for r in csv.DictReader(open(SPEND)))


def cmd_submit(a):
    s, cl = load_state(), client()
    pending = sum(c["est_usd"] for c in s["chunks"].values() if c.get("batch_id") and not c.get("collected"))
    for key, c in sorted(s["chunks"].items()):
        if c["name"] != a.name or c.get("batch_id"):
            continue
        total = spent_usd() + pending + c["est_usd"]
        if total > a.cap_usd:
            sys.exit(f"STOP: {key} would bring spend to ${total:.2f} (> cap ${a.cap_usd}); ask before going on")
        f = cl.files.create(file=open(REPO / c["requests"], "rb"), purpose="batch")
        b = cl.batches.create(input_file_id=f.id, endpoint="/v1/chat/completions", completion_window="24h",
                              metadata={"chunk": key})
        c.update({"file_id": f.id, "batch_id": b.id, "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        pending += c["est_usd"]
        save_state(s)
        print(f"submitted {key}: batch {b.id} ({c['n']} requests, est ${c['est_usd']}); committed total ${total:.2f}")
        if a.one:
            break


def cmd_status(a):
    s, cl = load_state(), client()
    for key, c in sorted(s["chunks"].items()):
        if not c.get("batch_id"):
            print(f"{key}: not submitted (est ${c['est_usd']})")
            continue
        b = cl.batches.retrieve(c["batch_id"])
        rc = b.request_counts
        print(f"{key}: {b.status}  {rc.completed}/{rc.total} done, {rc.failed} failed"
              + (f"  errors={b.errors}" if b.errors else "") + ("  [collected]" if c.get("collected") else ""))
        c["status"] = b.status
        if b.output_file_id:
            c["output_file_id"] = b.output_file_id
        if b.error_file_id:
            c["error_file_id"] = b.error_file_id
    save_state(s)
    print(f"recorded spend so far: ${spent_usd():.2f}")


def cmd_collect(a):
    from TTP.ttp import TTPClassifier
    parse = lambda txt: TTPClassifier._parse_output(None, txt)  # noqa: E731  (method does not use self)
    s, cl = load_state(), client()
    out_recs, new_rows = {}, []
    if a.out.exists():
        for l in open(a.out):
            r = json.loads(l)
            out_recs[r["id"]] = r
    for key, c in sorted(s["chunks"].items()):
        if c["name"] != a.name or not c.get("batch_id") or c.get("collected"):
            continue
        b = cl.batches.retrieve(c["batch_id"])
        if b.status != "completed":
            print(f"{key}: {b.status}, skipped")
            continue
        raw = WORK / f"{key}.output.jsonl"
        if not raw.exists():
            raw.write_bytes(cl.files.content(b.output_file_id).read())
        if b.error_file_id and not (WORK / f"{key}.errors.jsonl").exists():
            (WORK / f"{key}.errors.jsonl").write_bytes(cl.files.content(b.error_file_id).read())
        tin = tout = 0
        for l in open(raw):
            r = json.loads(l)
            resp = r.get("response") or {}
            rec = {"id": r["custom_id"], "provider": "openai-batch", "model": c["model"], "temperature": 0.0,
                   "batch_id": c["batch_id"]}
            if resp.get("status_code") != 200:
                rec.update(status="error", error=json.dumps(r.get("error") or resp.get("body"))[:500])
            else:
                body = resp["body"]
                txt = body["choices"][0]["message"]["content"] or ""
                u = body.get("usage") or {}
                tin += u.get("prompt_tokens", 0)
                tout += u.get("completion_tokens", 0)
                p = parse(txt)
                rec.update(system_fingerprint=body.get("system_fingerprint"), input_tokens=u.get("prompt_tokens"),
                           output_tokens=u.get("completion_tokens"), raw_output=txt,
                           label_found=bool(re.search(r"<Label>\s*\{", re.sub(r"```(?:json)?", "", txt))),
                           finish_reason=body["choices"][0].get("finish_reason"))
                if p.get("status") != "success":
                    rec.update(status="error", error=p.get("message"))
                elif DEGENERATE.search(txt):
                    rec.update(status="degenerate")
                else:
                    vals = [str(v) for v in p["labels"].values()]
                    tox = any("Intent" in v for v in vals)
                    rec.update(status="success", labels=p["labels"], toxic=tox,
                               topical=(not tox) and any("Topical" in v for v in vals), reasoning=p["reasoning"])
            out_recs[rec["id"]] = rec
        cost = tin * PRICE_IN + tout * PRICE_OUT
        new_rows.append({"chunk": key, "batch_id": c["batch_id"], "model": c["model"], "n": c["n"],
                         "prompt_tokens": tin, "completion_tokens": tout, "cost_usd": round(cost, 4),
                         "collected_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        c["collected"] = True
        print(f"{key}: collected, {tin} in / {tout} out tokens, ${cost:.2f}")
    if new_rows:
        new = not SPEND.exists()
        with open(SPEND, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(new_rows[0]))
            if new:
                w.writeheader()
            w.writerows(new_rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in out_recs.values():
            f.write(json.dumps(r) + "\n")
    save_state(s)
    from collections import Counter
    print("records:", len(out_recs), dict(Counter(r["status"] for r in out_recs.values())),
          "fingerprints:", dict(Counter(r.get("system_fingerprint") for r in out_recs.values())))
    print(f"recorded spend so far: ${spent_usd():.2f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--input", type=Path, required=True); b.add_argument("--name", required=True)
    b.add_argument("--limit", type=int); b.add_argument("--chunk", type=int, default=1500)
    b.add_argument("--model", default="gpt-4o-2024-11-20")
    s = sub.add_parser("submit"); s.add_argument("--name", required=True); s.add_argument("--cap-usd", type=float, default=95.0)
    s.add_argument("--one", action="store_true", help="submit only the next chunk")
    sub.add_parser("status")
    c = sub.add_parser("collect"); c.add_argument("--name", required=True); c.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"build": cmd_build, "submit": cmd_submit, "status": cmd_status, "collect": cmd_collect}[a.cmd](a)


if __name__ == "__main__":
    main()
