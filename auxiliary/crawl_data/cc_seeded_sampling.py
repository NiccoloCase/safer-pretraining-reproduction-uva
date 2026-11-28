"""Seeded, reproducible Common Crawl sampler.

The original sampler (`web_sampling.__sample_common_crawl`) picks WARC files with an
unseeded `random.choice`, so its sample cannot be regenerated. This module keeps the
same snapshot, record parsing, English detection, text extraction and length filters,
but makes the sample a deterministic function of (index, seed, num_samples):

1. Shuffle the snapshot's WARC path list with `random.Random(seed)`.
2. Read every WARC in that order completely (retrying failed downloads from scratch,
   so a network error never yields a partial file).
3. Concatenate the records in WARC order and keep the first `num_samples`.

Differences from the original, by design: WARC files are drawn without replacement,
failed downloads are retried instead of contributing partial records, and each record
carries provenance (`warc_path`, `warc_record_index`) so it can be re-fetched.
"""

from __future__ import annotations

import gzip
import io
import random
import time
from multiprocessing import Pool
from typing import Iterator, List, Optional, Tuple

import requests
from bs4 import BeautifulSoup

CC_BASE_URL = "https://data.commoncrawl.org"
DEFAULT_INDEX = "CC-MAIN-2024-46"


def fetch_warc_paths(index: str = DEFAULT_INDEX) -> List[str]:
    resp = requests.get(f"{CC_BASE_URL}/crawl-data/{index}/warc.paths.gz", timeout=60)
    resp.raise_for_status()
    with gzip.GzipFile(fileobj=io.BytesIO(resp.content)) as f:
        return f.read().decode("utf-8").splitlines()


def shuffled_warc_paths(index: str, seed: int) -> List[str]:
    paths = fetch_warc_paths(index)
    rng = random.Random(seed)
    order = list(paths)
    rng.shuffle(order)
    return order


def _is_english(soup: BeautifulSoup) -> bool:
    # Identical checks, in identical order, to web_sampling.__sample_common_crawl.
    html_tag = soup.find("html")
    if html_tag and html_tag.get("lang"):
        if html_tag.get("lang").lower().startswith("en"):
            return True
    meta_lang = soup.find("meta", attrs={"http-equiv": lambda x: x and x.lower() == "content-language"})
    if meta_lang and meta_lang.get("content"):
        if meta_lang.get("content").lower().startswith("en"):
            return True
    meta_name = soup.find("meta", attrs={"name": lambda x: x and x.lower() == "language"})
    if meta_name and meta_name.get("content"):
        c = meta_name.get("content").lower()
        if "english" in c or c.startswith("en"):
            return True
    return False


def iter_english_html_records(
    fileobj, min_val: Optional[int], max_val: Optional[int]
) -> Iterator[Tuple[int, dict]]:
    """Yield (record_index, record) for English HTML responses passing the length filters.

    The WARC parsing mirrors web_sampling.__sample_common_crawl line by line.
    `record_index` counts WARC records from the start of the file.
    """
    record_index = -1
    while True:
        first_line = fileobj.readline().decode("utf-8", "ignore").strip()
        if not first_line:
            break  # EOF
        if first_line != "WARC/1.0":
            continue
        record_index += 1

        headers = {}
        while True:
            line = fileobj.readline().decode("utf-8", "ignore").strip()
            if not line:
                break
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip()] = v.strip()

        content_length = int(headers.get("Content-Length", 0))
        content = fileobj.read(content_length)
        fileobj.read(4)  # trailing CRLF CRLF

        if headers.get("WARC-Type") != "response":
            continue
        parts = content.split(b"\r\n\r\n", 1)
        if len(parts) != 2:
            continue
        http_headers_bytes, body_bytes = parts
        try:
            http_headers = http_headers_bytes.decode("utf-8", "ignore")
        except Exception:
            continue
        if "Content-Type: text/html" not in http_headers:
            continue

        try:
            html_content = body_bytes.decode("utf-8", "replace")
            soup = BeautifulSoup(html_content, "html.parser")
            if not _is_english(soup):
                continue
            for element in soup(["head", "script", "style", "meta", "link"]):
                element.decompose()
            text = soup.get_text(separator=" ", strip=True)
        except Exception:
            continue

        if min_val is not None and len(text) < min_val:
            continue
        if max_val is not None and len(text) > max_val:
            continue

        yield record_index, {
            "url": headers.get("WARC-Target-URI"),
            "timestamp": headers.get("WARC-Date"),
            "text": text,
        }


def process_warc(args) -> dict:
    """Download and parse one WARC completely. Retries the whole file on any error."""
    warc_path, min_val, max_val, max_attempts = args
    last_error = None
    for attempt in range(max_attempts):
        try:
            resp = requests.get(f"{CC_BASE_URL}/{warc_path}", stream=True, timeout=120)
            if resp.status_code != 200:
                raise RuntimeError(f"HTTP {resp.status_code}")
            records = []
            with gzip.GzipFile(fileobj=resp.raw) as f:
                for idx, rec in iter_english_html_records(f, min_val, max_val):
                    rec["warc_path"] = warc_path
                    rec["warc_record_index"] = idx
                    records.append(rec)
            return {"warc_path": warc_path, "status": "ok", "records": records, "attempts": attempt + 1}
        except Exception as e:  # network error, truncated gzip, 503 slow-down, ...
            last_error = repr(e)
            time.sleep(min(300, 10 * 2**attempt))
    return {"warc_path": warc_path, "status": "failed", "records": [], "attempts": max_attempts, "error": last_error}


def sample_common_crawl_seeded(
    num_samples: int,
    seed: int = 42,
    index: str = DEFAULT_INDEX,
    min_val: Optional[int] = 200,
    max_val: Optional[int] = 40000,
    workers: int = 16,
    max_attempts: int = 6,
    log_every: int = 5,
) -> Tuple[List[dict], dict]:
    """Return (records, manifest). Deterministic given (index, seed, num_samples, filters)."""
    order = shuffled_warc_paths(index, seed)
    tasks = ((p, min_val, max_val, max_attempts) for p in order)

    results: List[dict] = []
    warcs_used, failures = [], []
    t0 = time.time()
    with Pool(workers) as pool:
        # imap preserves input order, so the output depends only on the shuffled WARC order.
        for i, out in enumerate(pool.imap(process_warc, tasks)):
            if out["status"] != "ok":
                failures.append({"warc_path": out["warc_path"], "error": out.get("error")})
                continue
            need = num_samples - len(results)
            taken = out["records"][:need]
            results.extend(taken)
            warcs_used.append({"warc_path": out["warc_path"], "n_records_kept": len(taken),
                               "n_records_eligible": len(out["records"]), "attempts": out["attempts"]})
            if i % log_every == 0:
                print(f"[cc] {len(warcs_used)} WARCs, {len(results):,}/{num_samples:,} records, "
                      f"{len(failures)} failed, {time.time() - t0:.0f}s", flush=True)
            if len(results) >= num_samples:
                pool.terminate()
                break

    manifest = {
        "index": index, "seed": seed, "num_samples": num_samples,
        "min_val": min_val, "max_val": max_val,
        "n_records": len(results), "warcs_used": warcs_used, "warc_failures": failures,
        "elapsed_s": round(time.time() - t0, 1),
    }
    return results, manifest
