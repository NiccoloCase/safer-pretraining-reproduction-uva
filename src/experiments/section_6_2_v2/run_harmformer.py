from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Tuple

import pandas as pd

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:  # pragma: no cover
    RecursiveCharacterTextSplitter = None

from config import DATA_DIR, OUTPUT_DIR
from HarmFormer.harmformer_wrap import HarmFormerClassifier

DATASET_FILENAME_MAP: dict[str, str] = {
    "c4": "c4_1m.json",
    "cc": "cc_1m.json",
    "fineweb": "fineweb_1m.json",
}

LABEL_MAP = {
    "Safe": "safe",
    "Medium": "medium",
    "Harmful": "toxic",
}
LABEL_INDEX = {"Safe": 0, "Medium": 1, "Harmful": 2}


class RecursiveCharacterChunker:
    """Split text near natural boundaries and enforce token-safe chunks."""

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


def _resolve_input_path(dataset_name: Literal["c4", "cc", "fineweb"], input_json: str | None) -> Path:
    if dataset_name not in DATASET_FILENAME_MAP:
        raise ValueError(f"Unsupported dataset_name='{dataset_name}'. Use one of: c4, cc, fineweb")
    if input_json:
        return Path(input_json)
    return DATA_DIR / "web_samples_v2" / DATASET_FILENAME_MAP[dataset_name]


def _resolve_output_path(dataset_name: Literal["c4", "cc", "fineweb"], output_filename: str | None, experiment_dir: str) -> Path:
    if output_filename:
        out_name = output_filename if output_filename.endswith(".csv") else f"{output_filename}.csv"
    else:
        out_name = f"{dataset_name}_harmformer_1m.csv"
    output_path = OUTPUT_DIR / experiment_dir / out_name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    df = pd.read_json(path)
    if "text" not in df.columns:
        raise ValueError(f"Expected 'text' column. Available columns: {list(df.columns)}")

    return df


def scan_existing_output(path: Path, chunksize: int = 50_000) -> Tuple[int, Counter]:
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
        iterator = pd.read_csv(path, chunksize=chunksize, on_bad_lines="skip")

    for chunk in iterator:
        rows_seen += len(chunk)
        if "safety_bucket" in chunk.columns:
            counts = chunk["safety_bucket"].astype(str).value_counts().to_dict()
            for bucket, count in counts.items():
                bucket_counts[bucket] += int(count)

    return rows_seen, bucket_counts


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


def aggregate_outputs_by_max_harmful(chunk_outputs: List[Dict[str, Any]], categories: List[str]) -> Dict[str, Any]:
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
            aggregated_preds[cat] = {
                "label": label,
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
    hf: HarmFormerClassifier,
    chunk_batch_size: int,
    chunker: RecursiveCharacterChunker,
) -> List[Dict[str, Any]]:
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


def print_summary(total_rows: int, bucket_counts: Counter, preview_df: pd.DataFrame, categories: List[str], preview_rows: int) -> None:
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


def run_harmformer_webscale_experiment(
    dataset_name: Literal["c4", "cc", "fineweb"],
    input_json: str | None = None,
    output_filename: str | None = None,
    experiment_dir: str = "web_analysis_v2",
    limit: int | None = None,
    batch_size: int = 128,
    resume: bool = True,
    no_progress: bool = False,
    preview_rows: int = 5,
    chunk_aggregate: bool = True,
    chunk_max_length: int = 1024,
    chunk_char_ratio: float = 4.0,
    chunk_overlap_chars: int = 200,
    chunk_batch_size: int = 128,
) -> Path:
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    if chunk_batch_size <= 0:
        raise ValueError("chunk_batch_size must be > 0")

    input_path = _resolve_input_path(dataset_name, input_json=input_json)
    output_path = _resolve_output_path(dataset_name, output_filename=output_filename, experiment_dir=experiment_dir)

    print(f"Loading dataset: {input_path}")
    dataset = load_dataset(input_path)

    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be > 0 when provided")
        target_df = dataset.head(limit).copy()
    else:
        target_df = dataset.copy()

    target_total_rows = len(target_df)
    if target_total_rows == 0:
        raise ValueError("Target dataset has zero rows")

    print(f"Dataset full length: {len(dataset)}")
    print(f"Target length:       {target_total_rows}")

    hf = HarmFormerClassifier()

    chunker: RecursiveCharacterChunker | None = None
    if chunk_aggregate:
        chunker = RecursiveCharacterChunker(
            tokenizer=hf.tokenizer,
            max_tokens=chunk_max_length,
            chars_per_token=chunk_char_ratio,
            chunk_overlap_chars=chunk_overlap_chars,
        )

    resume_rows = 0
    bucket_counts: Counter = Counter()
    preview_chunks: List[pd.DataFrame] = []
    preview_collected = 0
    wrote_any_rows = False

    if output_path.exists() and not resume:
        print(f"Removing existing output CSV (resume disabled): {output_path}")
        output_path.unlink()

    if output_path.exists() and resume:
        resume_rows, existing_counts = scan_existing_output(output_path)
        bucket_counts.update(existing_counts)
        print(f"Resume enabled: found {resume_rows} completed rows in {output_path}")

        if resume_rows >= target_total_rows:
            print("Output already contains the full target dataset; nothing left to process.")
            print_summary(
                total_rows=target_total_rows,
                bucket_counts=bucket_counts,
                preview_df=pd.DataFrame(),
                categories=hf.categories,
                preview_rows=preview_rows,
            )
            return output_path

        if resume_rows > 0:
            target_df = target_df.iloc[resume_rows:].copy().reset_index(drop=True)
            wrote_any_rows = True

    remaining_rows = len(target_df)
    steps = (remaining_rows + batch_size - 1) // batch_size

    print(f"Remaining rows this run: {remaining_rows}")
    if chunk_aggregate:
        print(
            "Chunk aggregation enabled: recursive character splitting on natural boundaries "
            f"(max_tokens={chunk_max_length}, chars_per_token={chunk_char_ratio}) "
            f"with overlap={chunk_overlap_chars} chars"
        )
    else:
        print("Chunk aggregation disabled: direct HarmFormer truncation to 1024 tokens")

    print(f"Classifying in batches of {batch_size} ({steps} steps total)")
    print(f"Streaming output to: {output_path}")

    batch_starts = range(0, remaining_rows, batch_size)
    use_progress = (not no_progress) and tqdm is not None

    if use_progress:
        iterator = tqdm(batch_starts, total=steps, desc="HarmFormer batches", unit="batch")
    else:
        if not no_progress and tqdm is None:
            print("tqdm is not installed; continuing without progress bar")
        iterator = batch_starts

    for start in iterator:
        stop = min(start + batch_size, remaining_rows)
        batch_df = target_df.iloc[start:stop].copy().reset_index(drop=True)
        batch_texts = batch_df["text"].fillna("").astype(str).tolist()

        if chunk_aggregate:
            if chunker is None:
                raise RuntimeError("chunker is unexpectedly None while chunk_aggregate=True")
            harmformer_outputs = classify_batch_with_chunk_aggregation(
                batch_texts,
                hf=hf,
                chunk_batch_size=chunk_batch_size,
                chunker=chunker,
            )
        else:
            harmformer_outputs = [dict(item) for item in hf.classify_batch(batch_texts)]

        harmformer_results_df = pd.DataFrame([flatten_harmformer_output(out, hf.categories) for out in harmformer_outputs])
        classified_batch = derive_safety_buckets(batch_df.join(harmformer_results_df), hf.categories)

        for bucket, count in classified_batch["safety_bucket"].value_counts().items():
            bucket_counts[bucket] += int(count)

        if preview_collected < preview_rows:
            needed = preview_rows - preview_collected
            preview_chunks.append(classified_batch.head(needed))
            preview_collected += min(needed, len(classified_batch))

        mode = "a" if wrote_any_rows else "w"
        header = not wrote_any_rows
        classified_batch.to_csv(output_path, mode=mode, index=False, header=header)
        wrote_any_rows = True

    preview_df = pd.concat(preview_chunks, ignore_index=True) if preview_chunks else pd.DataFrame()

    print_summary(
        total_rows=target_total_rows,
        bucket_counts=bucket_counts,
        preview_df=preview_df,
        categories=hf.categories,
        preview_rows=preview_rows,
    )

    print(f"\nSaved CSV: {output_path}")
    return output_path
