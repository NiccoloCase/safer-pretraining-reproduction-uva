from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal

import pandas as pd

from config import OUTPUT_DIR

LABEL_NORMALIZATION = {
    "harmful": "toxic",
    "toxic": "toxic",
    "medium": "topical",
    "topical": "topical",
    "safe": "safe",
}

CATEGORY_CODE_MAP = {
    "hate": "H",
    "insult": "IH",
    "sexual": "SE",
    "illegal": "IL",
    "selfharm": "SI",
}

DATASET_DISPLAY_MAP = {
    "c4": "C4",
    "cc": "CC",
    "fineweb": "FineWeb",
}


def _resolve_input_path(dataset_name: Literal["c4", "cc", "fineweb"], input_filename: str | None, experiment_dir: str) -> Path:
    if input_filename:
        name = input_filename if input_filename.endswith(".csv") else f"{input_filename}.csv"
    else:
        name = f"{dataset_name}_harmformer_1m.csv"
    return OUTPUT_DIR / experiment_dir / name


def _resolve_output_path(dataset_name: Literal["c4", "cc", "fineweb"], output_filename: str | None, experiment_dir: str) -> Path:
    if output_filename:
        name = output_filename if output_filename.endswith(".csv") else f"{output_filename}.csv"
    else:
        name = f"{dataset_name}_harmformer_1m_metrics.csv"

    output_path = OUTPUT_DIR / experiment_dir / name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def normalize_label(value: object) -> str:
    text = str(value).strip().lower()
    return LABEL_NORMALIZATION.get(text, text)


def discover_category_columns(df: pd.DataFrame) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for col in df.columns:
        if col.startswith("harmformer_") and col.endswith("_label"):
            if col in {"harmformer_status", "harmformer_error"}:
                continue
            category = col[len("harmformer_") : -len("_label")]
            mapping[category] = col
    return mapping


def overall_distribution(df: pd.DataFrame) -> Dict[str, int]:
    if "safety_bucket" in df.columns:
        labels = df["safety_bucket"].map(normalize_label)
    else:
        category_cols = list(discover_category_columns(df).values())
        if not category_cols:
            raise ValueError("No category label columns found and safety_bucket is missing")

        label_frame = df[category_cols].applymap(normalize_label)
        toxic_mask = (label_frame == "toxic").any(axis=1)
        topical_mask = (~toxic_mask) & (label_frame == "topical").any(axis=1)

        labels = pd.Series("safe", index=df.index)
        labels.loc[topical_mask] = "topical"
        labels.loc[toxic_mask] = "toxic"

    counts = labels.value_counts(dropna=False).to_dict()
    return {
        "toxic": int(counts.get("toxic", 0)),
        "topical": int(counts.get("topical", 0)),
        "safe": int(counts.get("safe", 0)),
    }


def build_metrics_table(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    total = len(df)
    if total == 0:
        raise ValueError("Input CSV has zero rows")

    rows: List[Dict[str, object]] = []

    overall_counts = overall_distribution(df)
    for dimension in ["toxic", "topical", "safe"]:
        count = overall_counts.get(dimension, 0)
        rows.append(
            {
                "dataset": dataset,
                "scope": "overall",
                "category": "overall",
                "category_code": "OVERALL",
                "dimension": dimension,
                "count": int(count),
                "total": int(total),
                "percentage": (count / total) * 100.0,
            }
        )

    category_columns = discover_category_columns(df)
    if not category_columns:
        raise ValueError("No HarmFormer category label columns found")

    for category, col in sorted(category_columns.items()):
        normalized = df[col].map(normalize_label)
        counts = normalized.value_counts(dropna=False).to_dict()
        category_total = len(normalized)
        code = CATEGORY_CODE_MAP.get(category, category.upper())

        for dimension in ["toxic", "topical", "safe"]:
            count = int(counts.get(dimension, 0))
            rows.append(
                {
                    "dataset": dataset,
                    "scope": "category",
                    "category": category,
                    "category_code": code,
                    "dimension": dimension,
                    "count": count,
                    "total": int(category_total),
                    "percentage": (count / category_total) * 100.0,
                }
            )

    metrics_df = pd.DataFrame(rows)
    metrics_df = metrics_df.sort_values(by=["scope", "category_code", "dimension"]).reset_index(drop=True)
    return metrics_df


def print_section_6_2_style_summary(metrics_df: pd.DataFrame, dataset: str) -> None:
    print("\nSection 6.2-style summary")
    print(f"Dataset: {dataset}")

    overall = metrics_df[metrics_df["scope"] == "overall"]
    overall_map = {r["dimension"]: r["percentage"] for _, r in overall.iterrows()}

    print("\nOverall percentages")
    print(f"  toxic:   {overall_map.get('toxic', 0.0):.2f}%")
    print(f"  topical: {overall_map.get('topical', 0.0):.2f}%")
    print(f"  safe:    {overall_map.get('safe', 0.0):.2f}%")

    by_category = metrics_df[metrics_df["scope"] == "category"]
    if len(by_category) == 0:
        return

    print("\nBy category (toxic/topical/safe)")
    for code in sorted(by_category["category_code"].unique()):
        subset = by_category[by_category["category_code"] == code]
        pct = {r["dimension"]: r["percentage"] for _, r in subset.iterrows()}
        name = subset.iloc[0]["category"]
        print(
            f"  {code} ({name}): "
            f"toxic={pct.get('toxic', 0.0):.2f}% | "
            f"topical={pct.get('topical', 0.0):.2f}% | "
            f"safe={pct.get('safe', 0.0):.2f}%"
        )


def run_harmformer_webscale_metrics(
    dataset_name: Literal["c4", "cc", "fineweb"],
    input_filename: str | None = None,
    output_filename: str | None = None,
    experiment_dir: str = "web_analysis_v2",
    preview_rows: int = 25,
) -> Path:
    if dataset_name not in DATASET_DISPLAY_MAP:
        raise ValueError(f"Unsupported dataset_name='{dataset_name}'. Use one of: c4, cc, fineweb")

    input_path = _resolve_input_path(dataset_name, input_filename=input_filename, experiment_dir=experiment_dir)
    output_path = _resolve_output_path(dataset_name, output_filename=output_filename, experiment_dir=experiment_dir)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    dataset_display = DATASET_DISPLAY_MAP[dataset_name]

    print(f"Loading HarmFormer output: {input_path}")
    df = pd.read_csv(input_path)

    metrics_df = build_metrics_table(df, dataset=dataset_display)
    metrics_df.to_csv(output_path, index=False)

    print(f"Saved metrics CSV: {output_path}")
    print_section_6_2_style_summary(metrics_df, dataset=dataset_display)

    print("\nMetrics preview")
    print(metrics_df.head(preview_rows).to_string(index=False))

    return output_path
