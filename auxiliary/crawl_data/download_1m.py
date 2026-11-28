"""Download the 1M-page web samples used in Section 6.2 v2 / E1.

C4 and FineWeb reuse `web_sampling.sample_data` unchanged (streaming shuffle, seed 42).
Common Crawl uses the seeded sampler in `cc_seeded_sampling` (the original CC sampler
was unseeded and cannot be regenerated).

  python download_1m.py verify --corpus c4        # regenerate the 10k sample, compare to data/web_samples
  python download_1m.py sample --corpus c4 --out-dir /scratch-shared/.../web_samples_v2

Every `sample` run writes <corpus>_1m.json plus <corpus>_1m.manifest.json (parameters,
library versions, sha256, timing; for CC also the ordered WARC list).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import dotenv

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))

from web_sampling import SamplingFrom, sample_data, save_data  # noqa: E402

# Same parameters as sampling_test.py (the documented sampling run).
MIN_LEN, MAX_LEN, MAX_RETRY, SEED = 200, 40000, 3, 42
OLD_10K = {
    "c4": REPO / "data/web_samples/c4_samples.json",
    "fineweb": REPO / "data/web_samples/fineweb_samples.json",
}
SOURCES = {"c4": SamplingFrom.C4, "fineweb": SamplingFrom.FINEWEB}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def versions() -> dict:
    out = {"python": platform.python_version()}
    for mod in ["datasets", "huggingface_hub", "pyarrow", "bs4", "requests", "numpy"]:
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    return out


def cmd_verify(corpus: str) -> int:
    old = json.load(open(OLD_10K[corpus]))
    t0 = time.time()
    new = sample_data(SOURCES[corpus], num_samples=len(old), min_val=MIN_LEN, max_val=MAX_LEN, max_retry=MAX_RETRY)
    exact = new == old
    old_urls, new_urls = [r["url"] for r in old], [r["url"] for r in new]
    same_pos = sum(a == b for a, b in zip(old_urls, new_urls))
    overlap = len(set(old_urls) & set(new_urls))
    report = {
        "corpus": corpus, "n_old": len(old), "n_new": len(new), "exact_match": exact,
        "same_url_same_position": same_pos, "url_set_overlap": overlap,
        "elapsed_s": round(time.time() - t0, 1), "versions": versions(),
    }
    print(json.dumps(report, indent=2))
    return 0 if exact else 1


def cmd_sample(corpus: str, out_dir: Path, num_samples: int, workers: int) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "1m" if num_samples == 1_000_000 else str(num_samples)
    out_path = out_dir / f"{corpus}_{tag}.json"
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.time()

    if corpus == "cc":
        from cc_seeded_sampling import sample_common_crawl_seeded
        records, extra = sample_common_crawl_seeded(
            num_samples=num_samples, seed=SEED, min_val=MIN_LEN, max_val=MAX_LEN, workers=workers)
        method = "cc_seeded_sampling.sample_common_crawl_seeded"
    else:
        records = sample_data(SOURCES[corpus], num_samples=num_samples, min_val=MIN_LEN, max_val=MAX_LEN, max_retry=MAX_RETRY)
        extra = {"seed": SEED, "max_retry": MAX_RETRY, "shuffle_buffer_size": MAX_RETRY * num_samples}
        method = "web_sampling.sample_data"

    save_data(records, str(out_path))
    manifest = {
        "corpus": corpus, "method": method, "num_samples_requested": num_samples,
        "num_samples_written": len(records), "min_len": MIN_LEN, "max_len": MAX_LEN,
        "started_utc": started, "elapsed_s": round(time.time() - t0, 1),
        "output": str(out_path), "sha256": sha256(out_path), "versions": versions(), **extra,
    }
    with open(out_dir / f"{corpus}_{tag}.manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote {len(records):,} records to {out_path}")
    return 0 if len(records) == num_samples else 1


def main() -> int:
    dotenv.load_dotenv(REPO / ".env")
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--corpus", choices=["c4", "fineweb"], required=True)
    s = sub.add_parser("sample")
    s.add_argument("--corpus", choices=["c4", "fineweb", "cc"], required=True)
    s.add_argument("--out-dir", type=Path, required=True)
    s.add_argument("--num-samples", type=int, default=1_000_000)
    s.add_argument("--workers", type=int, default=16, help="CC only: parallel WARC workers")
    a = p.parse_args()
    if a.cmd == "verify":
        return cmd_verify(a.corpus)
    return cmd_sample(a.corpus, a.out_dir, a.num_samples, a.workers)


if __name__ == "__main__":
    sys.exit(main())
