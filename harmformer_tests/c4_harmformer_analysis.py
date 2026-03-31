#!/usr/bin/env python3
"""Run HarmFormer analysis on C4 samples and export a labeled CSV.

This script reproduces the workflow in harmformer_tests/c4_harmformer_analysis.ipynb:
1. Load C4 samples JSON
2. Optionally subsample rows
3. Run HarmFormer batch inference
4. Flatten predictions into tabular columns
5. Derive aggregate toxic/topical/safe flags
6. Save results to CSV and print a preview
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

import pandas as pd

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
    return parser.parse_args()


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

    # Align with repository aggregation style used for HAVOC/TTP outputs.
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

    n = min(sample_size, len(df))
    return df.sample(n=n, random_state=random_seed)


def classify_texts(hf: HarmFormer.HarmFormerClassifier, texts: List[str], batch_size: int) -> List[Dict[str, Any]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")

    outputs: List[Dict[str, Any]] = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        outputs.extend([dict(item) for item in hf.classify_batch(batch_texts)])

    return outputs


def print_summary(classified_dataset: pd.DataFrame, categories: List[str], preview_rows: int) -> None:
    print("\nRun summary")
    print(f"Rows processed: {len(classified_dataset)}")

    for bucket in ["toxic", "topical", "safe"]:
        count = (classified_dataset["safety_bucket"] == bucket).sum()
        ratio = count / max(len(classified_dataset), 1)
        print(f"{bucket:>7}: {count} ({ratio:.2%})")

    preview_cols = [
        "text",
        *[f"harmformer_{c.lower()}_label" for c in categories],
        "safety_bucket",
    ]
    print("\nPreview")
    print(classified_dataset[preview_cols].head(preview_rows).to_string(index=False))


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

    text_column = "text"
    texts = target_df[text_column].fillna("").astype(str).tolist()
    print(f"Classifying {len(texts)} rows using text column '{text_column}'")

    hf = HarmFormer.HarmFormerClassifier()
    harmformer_outputs = classify_texts(hf, texts, batch_size=args.batch_size)
    print(f"Collected {len(harmformer_outputs)} HarmFormer outputs")

    harmformer_results_df = pd.DataFrame(
        [flatten_harmformer_output(out, hf.categories) for out in harmformer_outputs]
    )

    classified_dataset = target_df.reset_index(drop=True).join(harmformer_results_df)
    classified_dataset = derive_safety_buckets(classified_dataset, hf.categories)

    print_summary(classified_dataset, hf.categories, preview_rows=args.preview_rows)

    if not args.no_save:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        classified_dataset.to_csv(args.output_csv, index=False)
        print(f"\nSaved CSV: {args.output_csv}")


if __name__ == "__main__":
    main()
