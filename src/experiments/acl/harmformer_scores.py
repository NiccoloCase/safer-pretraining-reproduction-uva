"""HarmFormer scores at passage level and for truncated full text (E2b, E2c).

For each input page ({"id", "text"}), writes one JSONL record with:
  passage_probs   - list over passages (HarmFormer's own splitter: run_harmformer.RecursiveCharacterChunker,
                    1024 tokens, 4 chars/token, 200-char overlap) of 5x3 probabilities
                    [Hate, Insult, Sexual, Illegal, SelfHarm] x [Safe, Medium, Harmful]
  truncated_probs - 5x3 probabilities for one forward pass over the full text truncated to 1024 tokens
Page-level labels for any aggregation rule (max over passages as in the 1M run, mean, >=2 toxic
passages, first passage, truncation, probability thresholds) are computed afterwards from these.

  HF_HOME=... HF_HUB_OFFLINE=1 python harmformer_scores.py --input pages.jsonl --output scores.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))


def probs_matrix(out: dict, categories) -> list | None:
    if out.get("status") != "success":
        return None
    return [out["predictions"][c]["probabilities"] for c in categories]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--trunc-length", type=int, default=1024, help="tokens for the single truncated pass (512 = released SafeC4 procedure)")
    ap.add_argument("--trunc-only", action="store_true", help="skip passage-level scoring")
    args = ap.parse_args()

    from experiments.section_6_2_v2.run_harmformer import RecursiveCharacterChunker
    from HarmFormer.harmformer_wrap import HarmFormerClassifier
    hf = HarmFormerClassifier()
    chunker = RecursiveCharacterChunker(tokenizer=hf.tokenizer, max_tokens=1024, chars_per_token=4.0, chunk_overlap_chars=200)

    done = set()
    if args.output.exists():
        done = {json.loads(l)["id"] for l in open(args.output)}
    pages = [p for p in map(json.loads, open(args.input)) if p["id"] not in done]
    print(f"{len(pages)} pages to score ({len(done)} already done)", flush=True)
    t0 = time.time()
    with open(args.output, "a") as out:
        for start in range(0, len(pages), 64):
            block = pages[start:start + 64]
            chunks, owner = [], []
            for i, p in enumerate(block):
                if args.trunc_only:
                    break
                for c in chunker.split_text(p.get("text") or ""):
                    chunks.append(c); owner.append(i)
            chunk_out = []
            for b in range(0, len(chunks), args.batch_size):
                chunk_out += hf.classify_batch(chunks[b:b + args.batch_size])
            trunc_out = []
            for b in range(0, len(block), args.batch_size):
                trunc_out += hf.classify_batch([p.get("text") or "" for p in block[b:b + args.batch_size]], max_length=args.trunc_length)
            per_page = [[] for _ in block]
            for o, i in zip(chunk_out, owner):
                per_page[i].append(probs_matrix(o, hf.categories))
            for i, p in enumerate(block):
                out.write(json.dumps({"id": p["id"], "n_passages": None if args.trunc_only else len(per_page[i]),
                                      "passage_probs": None if args.trunc_only else per_page[i],
                                      "truncated_probs": probs_matrix(trunc_out[i], hf.categories),
                                      "trunc_length": args.trunc_length}) + "\n")
            out.flush()
            print(f"{start + len(block)}/{len(pages)} pages, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
