from typing import Literal

from experiments.section_6_2_v2.metrics import run_harmformer_webscale_metrics
from experiments.section_6_2_v2.run_harmformer import run_harmformer_webscale_experiment


def run_section_6_2_v2(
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
):
    return run_harmformer_webscale_experiment(
        dataset_name=dataset_name,
        input_json=input_json,
        output_filename=output_filename,
        experiment_dir=experiment_dir,
        limit=limit,
        batch_size=batch_size,
        resume=resume,
        no_progress=no_progress,
        preview_rows=preview_rows,
        chunk_aggregate=chunk_aggregate,
        chunk_max_length=chunk_max_length,
        chunk_char_ratio=chunk_char_ratio,
        chunk_overlap_chars=chunk_overlap_chars,
        chunk_batch_size=chunk_batch_size,
    )


def run_section_6_2_v2_metrics(
    dataset_name: Literal["c4", "cc", "fineweb"],
    input_filename: str | None = None,
    output_filename: str | None = None,
    experiment_dir: str = "web_analysis_v2",
    preview_rows: int = 25,
):
    return run_harmformer_webscale_metrics(
        dataset_name=dataset_name,
        input_filename=input_filename,
        output_filename=output_filename,
        experiment_dir=experiment_dir,
        preview_rows=preview_rows,
    )
