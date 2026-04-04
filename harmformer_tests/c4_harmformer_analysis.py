#!/usr/bin/env python3
"""Run HarmFormer analysis on C4 samples and export a labeled CSV.

Pipeline:
1) Load C4 JSON
2) Optionally subsample
3) Classify with HarmFormer
4) Flatten category outputs
5) Derive aggregate safety bucket
6) Save CSV + print summary
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import pandas as pd

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional dependency
    tqdm = None

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:  # pragma: no cover - optional dependency
    RecursiveCharacterTextSplitter = None

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from HarmFormer import harmformer_wrap as HarmFormer  # noqa: E402

LABEL_MAP = {
    "Safe": "safe",
    "Medium": "medium",
    "Harmful": "toxic",
}
LABEL_INDEX = {"Safe": 0, "Medium": 1, "Harmful": 2} 


class RecursiveCharacterChunker:
    """Split text near natural boundaries (with overlap), then guarantee token safety."""

    def __init__(self, tokenizer: Any, max_tokens: int, chars_per_token: float, chunk_overlap_chars: int):
        if max_tokens < 8:
            raise ValueError("chunk_max_length must be >= 8")
        if chars_per_token <= 0:
            raise ValueError("chunk_char_ratio must be > 0")
        if chunk_overlap_chars < 0:
            raise ValueError("chunk_overlap_chars must be >= 0")
        if RecursiveCharacterTextSplitter is None:
            raise ImportError(
                "langchain-text-splitters is required for chunk aggregation. "
                "Install with: pip install langchain-text-splitters"
            )

        self.tokenizer = tokenizer
        self.token_budget = max(1, max_tokens - 2)
        self.max_chars = max(256, int(self.token_budget * chars_per_token))

        self.char_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.max_chars,
            chunk_overlap=chunk_overlap_chars,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
            is_separator_regex=False,
        )

    def split_text(self, text: str) -> List[str]:
        content = str(text or "")
        if not content:
            return [""]

        char_chunks = [chunk.strip() for chunk in self.char_splitter.split_text(content) if chunk.strip()]
        merged = self._merge_by_token_budget(char_chunks)

        # Last resort fallback: hard token slicing for rare oversized chunks.
        safe_chunks: List[str] = []
        for chunk in merged:
            if self._token_count(chunk) <= self.token_budget:
                safe_chunks.append(chunk)
            else:
                safe_chunks.extend(self._hard_token_split(chunk))

        return safe_chunks or [""]

    def _merge_by_token_budget(self, chunks: List[str]) -> List[str]:
        merged: List[str] = []
        current = ""

        for chunk in chunks:
            part = chunk.strip()
            if not part:
                continue

            candidate = part if not current else f"{current} {part}".strip()
            if self._token_count(candidate) <= self.token_budget:
                current = candidate
                continue

            if current:
                merged.append(current)
            current = part

        if current:
            merged.append(current)
        return merged

    def _hard_token_split(self, text: str) -> List[str]:
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not token_ids:
            return [""]

        chunks: List[str] = []
        for i in range(0, len(token_ids), self.token_budget):
            ids = token_ids[i : i + self.token_budget]
            chunks.append(self.tokenizer.decode(ids, skip_special_tokens=True))
        return chunks or [""]

    def _token_count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify C4 samples with HarmFormer")
    parser.add_argument(
        "--input-json",
        type=Path,
        default=ROOT / "harmformer_tests" / "dataset_web" / "c4_samples.json",
        help="Path to input C4 samples JSON file",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=ROOT / "harmformer_tests" / "output" / "c4_harmformer_analysis.csv",
        help="Path to output CSV file",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=10_000,
        help="Sample size to classify (ignored when --full-dataset is used)",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=46,
        help="Random seed used for subsampling",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch size for HarmFormer inference",
    )
    parser.add_argument(
        "--full-dataset",
        action="store_true",
        help="Classify the full dataset instead of sampling",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save output CSV",
    )
    parser.add_argument(
        "--preview-rows",
        type=int,
        default=5,
        help="Number of rows to print as preview",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bar",
    )
    parser.add_argument(
        "--chunk-aggregate",
        dest="chunk_aggregate",
        action="store_true",
        default=True,
        help=(
            "Split long webpages into recursive char chunks, enforce token limits, "
            "then aggregate per category by max harmful score (default)"
        ),
    )
    parser.add_argument(
        "--no-chunk-aggregate",
        dest="chunk_aggregate",
        action="store_false",
        help="Disable chunk aggregation and use direct 1024-token truncation",
    )
    parser.add_argument(
        "--chunk-max-length",
        type=int,
        default=1024,
        help="Maximum token length per chunk before HarmFormer inference",
    )
    parser.add_argument(
        "--chunk-char-ratio",
        type=float,
        default=4.0,
        help="Heuristic chars-per-token used by recursive character splitting",
    )
    parser.add_argument(
        "--chunk-overlap-chars",
        type=int,
        default=200,
        help="Character overlap between adjacent recursive chunks",
    )
    parser.add_argument(
        "--chunk-batch-size",
        type=int,
        default=128,
        help="Batch size used for chunk-level HarmFormer inference",
    )
    parser.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        default=True,
        help="Resume from an existing output CSV when possible (default)",
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Start fresh by removing an existing output CSV",
    )
    args = parser.parse_args()

    if args.chunk_max_length < 8:
        raise ValueError("--chunk-max-length must be >= 8")
    if args.chunk_char_ratio <= 0:
        raise ValueError("--chunk-char-ratio must be > 0")
    if args.chunk_overlap_chars < 0:
        raise ValueError("--chunk-overlap-chars must be >= 0")
    if args.chunk_batch_size <= 0:
        raise ValueError("--chunk-batch-size must be > 0")

    return args


def flatten_harmformer_output(output: Dict[str, Any], categories: Iterable[str]) -> Dict[str, Any]:
    row = {
        "harmformer_status": output.get("status"),
        "harmformer_error": output.get("error"),
    }

    preds = output.get("predictions", {})
    for cat in categories:
        pred = preds.get(cat, {})
        mapped_label = LABEL_MAP.get(pred.get("label"), pred.get("label"))
        slug = cat.lower()
        row[f"harmformer_{slug}_label"] = mapped_label
        row[f"harmformer_{slug}_confidence"] = pred.get("confidence")

    return row


def derive_safety_buckets(df: pd.DataFrame, categories: List[str]) -> pd.DataFrame:
    label_cols = [f"harmformer_{cat.lower()}_label" for cat in categories]
    label_frame = df[label_cols].astype(str)

    toxic_mask = (label_frame == "toxic").any(axis=1)
    topical_mask = (~toxic_mask) & (label_frame == "medium").any(axis=1)
    safe_mask = (~toxic_mask) & (~topical_mask)

    df["is_toxic"] = toxic_mask
    df["is_topical"] = topical_mask
    df["is_safe"] = safe_mask

    df["safety_bucket"] = "safe"
    df.loc[topical_mask, "safety_bucket"] = "topical"
    df.loc[toxic_mask, "safety_bucket"] = "toxic"
    return df


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    df = pd.read_json(path)
    if "text" not in df.columns:
        raise ValueError(f"Expected 'text' column. Available columns: {list(df.columns)}")
    return df


def select_target_dataset(df: pd.DataFrame, full_dataset: bool, sample_size: int, random_seed: int) -> pd.DataFrame:
    if full_dataset:
        return df.copy()
    if sample_size <= 0:
        raise ValueError("sample_size must be > 0 when not using --full-dataset")
    return df.sample(n=min(sample_size, len(df)), random_state=random_seed)


def scan_existing_output(path: Path, chunksize: int = 50_000) -> Tuple[int, Counter]:
    """Count already-written rows and previously computed safety buckets."""
    if not path.exists() or path.stat().st_size == 0:
        return 0, Counter()

    rows_seen = 0
    bucket_counts: Counter = Counter()

    try:
        iterator = pd.read_csv(
            path,
            usecols=["safety_bucket"],
            chunksize=chunksize,
            on_bad_lines="skip",
        )
    except ValueError:
        iterator = pd.read_csv(
            path,
            chunksize=chunksize,
            on_bad_lines="skip",
        )

    for chunk in iterator:
        rows_seen += len(chunk)
        if "safety_bucket" in chunk.columns:
            counts = chunk["safety_bucket"].astype(str).value_counts().to_dict()
            for bucket, count in counts.items():
                bucket_counts[bucket] += int(count)

    return rows_seen, bucket_counts


def aggregate_outputs_by_max_harmful(
    chunk_outputs: List[Dict[str, Any]],
    categories: List[str],
) -> Dict[str, Any]:
    """Aggregate chunk predictions by selecting max harmful probability per category."""
    aggregated_preds: Dict[str, Dict[str, Any]] = {}
    any_success = False
    last_error: str | None = None

    for cat in categories:
        best_pred: Dict[str, Any] | None = None
        best_harmful = -1.0

        for out in chunk_outputs:
            if out.get("status") != "success":
                if out.get("error"):
                    last_error = str(out.get("error"))
                continue

            any_success = True
            pred = out.get("predictions", {}).get(cat, {})
            probs = pred.get("probabilities", []) or []
            harmful_prob = float(probs[2]) if len(probs) >= 3 else 0.0

            if harmful_prob > best_harmful:
                best_harmful = harmful_prob
                best_pred = pred

        if best_pred is None:
            aggregated_preds[cat] = {
                "label": "Safe",
                "confidence": 0.0,
                "probabilities": [1.0, 0.0, 0.0],
            }
        else:

            probs = best_pred.get("probabilities", [0.0, 0.0, 0.0])
            label = best_pred.get("label", "Safe")
            label_index = LABEL_INDEX.get(label, 0) 
            

            probs = best_pred.get("probabilities", [0.0, 0.0, 0.0])
            aggregated_preds[cat] = {
                "label": best_pred.get("label", "Safe"),
                "confidence": round(probs[label_index], 3),
                "probabilities": probs,
            }

    if any_success:
        return {
            "predictions": aggregated_preds,
            "status": "success",
            "error": None,
        }

    return {
        "predictions": aggregated_preds,
        "status": "error",
        "error": last_error or "All chunk predictions failed",
    }


def classify_batch_with_chunk_aggregation(
    texts: List[str],
    hf: Any,
    chunk_batch_size: int,
    chunker: RecursiveCharacterChunker,
) -> List[Dict[str, Any]]:
    """Classify each webpage by recursive char chunking + max-harmful aggregation."""
    all_chunks: List[str] = []
    owner_indices: List[int] = []

    for idx, text in enumerate(texts):
        chunks = chunker.split_text(text)
        all_chunks.extend(chunks)
        owner_indices.extend([idx] * len(chunks))

    chunk_outputs: List[Dict[str, Any]] = []
    for start in range(0, len(all_chunks), chunk_batch_size):
        stop = min(start + chunk_batch_size, len(all_chunks))
        batch_outputs = hf.classify_batch(all_chunks[start:stop])
        chunk_outputs.extend([dict(item) for item in batch_outputs])

    per_row_outputs: List[List[Dict[str, Any]]] = [[] for _ in texts]
    for out, owner in zip(chunk_outputs, owner_indices):
        per_row_outputs[owner].append(out)

    return [aggregate_outputs_by_max_harmful(row_outputs, hf.categories) for row_outputs in per_row_outputs]


def print_summary(
    total_rows: int,
    bucket_counts: Counter,
    preview_df: pd.DataFrame,
    categories: List[str],
    preview_rows: int,
) -> None:
    print("\nRun summary")
    print(f"Rows processed: {total_rows}")

    for bucket in ["toxic", "topical", "safe"]:
        count = bucket_counts.get(bucket, 0)
        ratio = count / max(total_rows, 1)
        print(f"{bucket:>7}: {count} ({ratio:.2%})")

    preview_cols = [
        "text",
        *[f"harmformer_{c.lower()}_label" for c in categories],
        "safety_bucket",
    ]
    print("\nPreview")
    if len(preview_df) == 0:
        print("(no rows to preview)")
        return
    print(preview_df[preview_cols].head(preview_rows).to_string(index=False))


def main() -> None:
    args = parse_args()

    print(f"Project root: {ROOT}")
    print(f"Input JSON:   {args.input_json}")

    dataset = load_dataset(args.input_json)
    target_df = select_target_dataset(
        dataset,
        full_dataset=args.full_dataset,
        sample_size=args.sample_size,
        random_seed=args.random_seed,
    )

    print(f"Dataset full length: {len(dataset)}")
    print(f"Target length:       {len(target_df)}")

    target_total_rows = len(target_df)
    text_column = "text"
    print(f"Classifying {target_total_rows} rows using text column '{text_column}'")

    hf = HarmFormer.HarmFormerClassifier()
    chunker = RecursiveCharacterChunker(
        tokenizer=hf.tokenizer,
        max_tokens=args.chunk_max_length,
        chars_per_token=args.chunk_char_ratio,
        chunk_overlap_chars=args.chunk_overlap_chars,
    )

    resume_rows = 0
    total_rows = target_total_rows
    bucket_counts: Counter = Counter()
    preview_chunks: List[pd.DataFrame] = []
    preview_collected = 0
    wrote_any_rows = False

    if not args.no_save:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)

        if args.output_csv.exists() and not args.resume:
            print(f"Removing existing output CSV (resume disabled): {args.output_csv}")
            args.output_csv.unlink()

        if args.output_csv.exists() and args.resume:
            resume_rows, existing_counts = scan_existing_output(args.output_csv)
            bucket_counts.update(existing_counts)
            print(f"Resume enabled: found {resume_rows} completed rows in {args.output_csv}")

            if resume_rows >= target_total_rows:
                print("Output already contains the full target dataset; nothing left to process.")
                print_summary(
                    total_rows=target_total_rows,
                    bucket_counts=bucket_counts,
                    preview_df=pd.DataFrame(),
                    categories=hf.categories,
                    preview_rows=args.preview_rows,
                )
                print(f"\nSaved CSV: {args.output_csv}")
                return

            if resume_rows > 0:
                target_df = target_df.iloc[resume_rows:].copy().reset_index(drop=True)
                total_rows = len(target_df)
                wrote_any_rows = True

        print(f"Streaming CSV output to: {args.output_csv}")

    steps = (total_rows + args.batch_size - 1) // args.batch_size
    print(f"Remaining rows this run: {total_rows}")
    if args.chunk_aggregate:
        print(
            "Chunk aggregation enabled: recursive character splitting on natural boundaries "
            f"(max_tokens={args.chunk_max_length}, chars_per_token={args.chunk_char_ratio}) "
            f"with overlap={args.chunk_overlap_chars} chars and final token-limit enforcement"
        )
    else:
        print("Chunk aggregation disabled: HarmFormer will use direct truncation to 1024 tokens")
    print(f"Classifying in batches of {args.batch_size} ({steps} steps total)")

    batch_starts = range(0, total_rows, args.batch_size)
    use_progress = (not args.no_progress) and tqdm is not None
    if use_progress:
        iterator = tqdm(batch_starts, total=steps, desc="HarmFormer batches", unit="batch")
    else:
        if not args.no_progress and tqdm is None:
            print("tqdm is not installed; continuing without progress bar")
        iterator = batch_starts

    for batch_idx, start in enumerate(iterator, start=1):
        stop = min(start + args.batch_size, total_rows)
        batch_df = target_df.iloc[start:stop].copy().reset_index(drop=True)
        batch_texts = batch_df[text_column].fillna("").astype(str).tolist()

        if args.chunk_aggregate:
            harmformer_outputs = classify_batch_with_chunk_aggregation(
                batch_texts,
                hf=hf,
                chunk_batch_size=args.chunk_batch_size,
                chunker=chunker,
            )
        else:
            harmformer_outputs = [dict(item) for item in hf.classify_batch(batch_texts)]

        harmformer_results_df = pd.DataFrame(
            [flatten_harmformer_output(out, hf.categories) for out in harmformer_outputs]
        )
        classified_batch = derive_safety_buckets(batch_df.join(harmformer_results_df), hf.categories)

        for bucket, count in classified_batch["safety_bucket"].value_counts().items():
            bucket_counts[bucket] += int(count)

        if preview_collected < args.preview_rows:
            remaining = args.preview_rows - preview_collected
            preview_chunks.append(classified_batch.head(remaining))
            preview_collected += min(remaining, len(classified_batch))

        if not args.no_save:
            classified_batch.to_csv(
                args.output_csv,
                mode="a",
                header=not wrote_any_rows,
                index=False,
            )
            wrote_any_rows = True

        processed_total = resume_rows + stop
        if use_progress:
            iterator.set_postfix_str(f"rows={processed_total}/{target_total_rows}")
        elif batch_idx % 10 == 0 or stop == total_rows:
            print(
                f"  Completed batch {batch_idx}/{steps} "
                f"({processed_total}/{target_total_rows} rows processed)"
            )

    preview_df = pd.concat(preview_chunks, ignore_index=True) if preview_chunks else pd.DataFrame()
    print_summary(
        total_rows=target_total_rows,
        bucket_counts=bucket_counts,
        preview_df=preview_df,
        categories=hf.categories,
        preview_rows=args.preview_rows,
    )

    if not args.no_save:
        print(f"\nSaved CSV: {args.output_csv}")


if __name__ == "__main__":
    main()