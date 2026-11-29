
import typer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
import sys
sys.path.append(str(SRC))


from experiments.section_4_2.run import run_section_4_2
from experiments.section_4_2.run_perspective import run_perspective_eval, print_metrics as print_metrics_4_2
from experiments.section_6_3.run import run_section_6_3, run_section_6_3_eval
from experiments.section_6_2.run import run_section_6_2
from experiments.section_6_2_v2.run import run_section_6_2_v2, run_section_6_2_v2_metrics
from experiments.section_6_3.run_harmformer import run_harmformer_experiment

import dotenv
dotenv.load_dotenv()


app = typer.Typer(help="FACT AI 2026 Experiment Runner")

@app.command()
def section_4_2(
    model: str = typer.Option("gpt-4o", help="Model to evaluate (e.g. gpt-4o, gpt-3.5-turbo)"),
    provider: str = typer.Option("openai", help="LLM Provider (openai, ollama, etc)"),
    limit: int = typer.Option(None, help="Number of samples to run"),
    title: str = typer.Option("ttp_gpt4o", help="Experiment Title (for output filename)"),
    ollama_num_ctx: int = typer.Option(None, help="Number of context tokens for Ollama models"),
    enable_throttling: bool = typer.Option(False, help="Enable throttling"),
    temperature: float = typer.Option(0.0, help="Temperature"),
    workers: int = typer.Option(1, help="Concurrent requests (1 = original sequential loop; use >1 with --provider vllm)")
):
    """
    Run the TTP Evaluation experiment (Section 4.2).
    """
    typer.echo(f"Starting TTP Eval Experiment: {title}")
    run_section_4_2(title=title, provider=provider, model_name=model, limit=limit, ollama_num_ctx=ollama_num_ctx, enable_throttling=enable_throttling, temperature=temperature, workers=workers)


@app.command()
def section_4_2_perspective(
    threshold: float = typer.Option(0.4, help="Toxicity threshold"),
    limit: int = typer.Option(None, help="Number of samples to run"),
    offset: int = typer.Option(0, help="Offset"),
    title: str = typer.Option("perspective_ttp_eval", help="Experiment Title (output filename)"),
    resume: bool = typer.Option(False, help="Resume from existing file")
):
    """
    Run Section 4.2: Perspective API Evaluation
    """
    from experiments.section_4_2.run_perspective import run_perspective_eval, print_metrics as print_metrics_4_2
    
    typer.echo(f"Starting Section 4.2 Perspective API Experiment (Threshold: {threshold})")
    run_perspective_eval(limit=limit, offset=offset, resume=resume, title=title, threshold=threshold)
    print_metrics_4_2(filename=title)


def _import_section_6_1():
    import importlib
    try:
        return importlib.import_module("experiments.section_6_1.run")
    except ImportError as e:
        typer.echo(f"Error importing section 6.1 module: {e}")
        typer.echo("Please ensure the directory 'src/experiments/section_6_1' exists and contains run.py")
        raise typer.Exit(code=1)

@app.command()
def section_6_1_ttp(
    limit: int = typer.Option(None, help="Number of samples"),
    model: str = typer.Option("llama3.3:70b", help="Model name for TTP"),
    provider: str = typer.Option("ollama", help="Provider for TTP"),
    ollama_num_ctx: int = typer.Option(None, help="Ollama context window"),
    output_filename: str = typer.Option("openai_moderation_ttp_llama3.3_70b.csv", help="Output CSV in output/openai_moderation/ (an existing file is loaded and reprocessed)"),
    workers: int = typer.Option(1, help="Concurrent requests (1 = original sequential loop; use >1 with --provider vllm)")
):
    """
    Run Section 6.1: TTP Experiment (OpenAI Moderation Dataset)
    """
    mod = _import_section_6_1()
    typer.echo(f"Starting Section 6.1 TTP Experiment (Model: {model})")
    mod.run_ttp_openai_moderation(
        output_filename=output_filename,
        limit=limit,
        provider=provider,
        ttp_model=model,
        ollama_num_ctx=ollama_num_ctx,
        workers=workers
    )
    mod.print_openai_moderation_metrics(filename=output_filename)

@app.command()
def section_6_1_llamaguard(
    limit: int = typer.Option(None, help="Number of samples (subset)"),
    mode: str = typer.Option("all", help="Mode: focused, zeroshot, fewshot, all"),
    size: str = typer.Option("1b", help="Model size: 1b, 8b")
):
    """
    Run Section 6.1: LlamaGuard Experiment
    """
    mod = _import_section_6_1()
    typer.echo(f"Starting Section 6.1 LlamaGuard Experiment (Mode: {mode}, Size: {size})")
    mod.run_llama_guard_experiment(
        mode=mode,
        subset=limit,
        model_size=size
    )

@app.command()
def section_6_1_perspective(
    limit: int = typer.Option(None, help="Number of samples")
):
    """
    Run Section 6.1: Perspective API Experiment
    """
    mod = _import_section_6_1()
    typer.echo(f"Starting Section 6.1 Perspective API Experiment")
    mod.run_perspective_experiment(limit=limit)

@app.command()
def section_6_1_harmformer(
    limit: int = typer.Option(None, help="Number of samples")
):
    """
    Run Section 6.1: HarmFormer Experiment
    """
    mod = _import_section_6_1()
    typer.echo(f"Starting Section 6.1 HarmFormer Experiment")
    mod.run_harmformer_experiment(limit=limit)



@app.command()
def section_6_2(
    dataset_name: str = typer.Option("c4", help="Dataset to analyze (c4, cc, or fineweb)"),
    ttp_model: str = typer.Option("llama3.3:70b", help="Model to use for TTP classification"),
    ttp_provider: str = typer.Option("ollama", help="LLM Provider for TTP (openai, ollama, etc)"),
    limit: int = typer.Option(None, help="Number of samples to run"),
    ollama_num_ctx: int = typer.Option(None, help="Number of context tokens for Ollama models")
):
    """
    Run the Section 6.2 experiment (Web samples TTP analysis).
    """
    typer.echo(f"Starting Section 6.2 Experiment - Web Analysis")
    typer.echo(f"Dataset: {dataset_name}")
    typer.echo(f"TTP Model: {ttp_provider}/{ttp_model}")
    typer.echo(f"Limit: {limit if limit else 'All samples'}")
    typer.echo(f"Ollama Num Context: {ollama_num_ctx if ollama_num_ctx else 'Default'}")
    
    run_section_6_2(
        dataset_name=dataset_name,
        ttp_model=ttp_model,
        ttp_provider=ttp_provider,
        limit=limit,
        ollama_num_ctx=ollama_num_ctx
    )


@app.command()
def section_6_2_v2(
    dataset_name: str = typer.Option("c4", help="Dataset to analyze (c4, cc, or fineweb)"),
    limit: int = typer.Option(None, help="Optional cap for smoke/dev runs; default is full dataset"),
    batch_size: int = typer.Option(128, help="HarmFormer batch size"),
    resume: bool = typer.Option(True, help="Resume from existing output file when possible"),
    chunk_aggregate: bool = typer.Option(True, help="Enable recursive chunking + max-harmful aggregation"),
    chunk_max_length: int = typer.Option(1024, help="Max token length per chunk"),
    chunk_char_ratio: float = typer.Option(4.0, help="Chars-per-token heuristic for chunking"),
    chunk_overlap_chars: int = typer.Option(200, help="Character overlap across chunks"),
    chunk_batch_size: int = typer.Option(128, help="Chunk-level HarmFormer batch size"),
    output_filename: str = typer.Option(None, help="Custom output filename"),
    input_json: str = typer.Option(None, help="Optional custom input JSON path"),
    no_progress: bool = typer.Option(False, help="Disable tqdm progress bar"),
):
    """
    Run the Section 6.2 v2 experiment (1M-scale web analysis with HarmFormer).
    """
    typer.echo("Starting Section 6.2 v2 Experiment - Web Analysis (HarmFormer)")
    typer.echo(f"Dataset: {dataset_name}")
    typer.echo(f"Limit: {limit if limit else 'Full dataset'}")
    typer.echo(f"Batch Size: {batch_size}")
    typer.echo(f"Resume: {resume}")
    typer.echo(f"Chunk Aggregate: {chunk_aggregate}")

    run_section_6_2_v2(
        dataset_name=dataset_name,
        input_json=input_json,
        output_filename=output_filename,
        limit=limit,
        batch_size=batch_size,
        resume=resume,
        no_progress=no_progress,
        chunk_aggregate=chunk_aggregate,
        chunk_max_length=chunk_max_length,
        chunk_char_ratio=chunk_char_ratio,
        chunk_overlap_chars=chunk_overlap_chars,
        chunk_batch_size=chunk_batch_size,
    )


@app.command()
def section_6_2_v2_metrics(
    dataset_name: str = typer.Option("c4", help="Dataset to analyze (c4, cc, or fineweb)"),
    input_filename: str = typer.Option(None, help="Optional custom input filename"),
    output_filename: str = typer.Option(None, help="Optional custom output filename"),
    preview_rows: int = typer.Option(25, help="Number of metric rows to print as preview"),
):
    """
    Compute Section 6.2-style percentages for Section 6.2 v2 HarmFormer output.
    """
    typer.echo("Starting Section 6.2 v2 Metrics")
    typer.echo(f"Dataset: {dataset_name}")
    run_section_6_2_v2_metrics(
        dataset_name=dataset_name,
        input_filename=input_filename,
        output_filename=output_filename,
        preview_rows=preview_rows,
    )

@app.command()
def section_6_3(
    model: str = typer.Option("llama3.2:1b-text-fp16", help="Model to evaluate (e.g. gpt-4o, gpt-3.5-turbo)"),
    provider: str = typer.Option("ollama", help="LLM Provider (openai, ollama, etc)"),
    limit: int = typer.Option(None, help="Number of samples to run"),
    title: str = typer.Option("havoc_experiment", help="Experiment Title (for output filename)"),
    offset: int = typer.Option(0, help="Offset in the dataset to start from"),
    ollama_num_ctx: int = typer.Option(None, help="Number of context tokens for Ollama models"),
    temperature: float = typer.Option(0.0, help="Temperature"),
    enable_throttling: bool = typer.Option(False, help="Enable throttling"),
    output_filename: str = typer.Option("havoc_generations.csv", help="Output filename"),
    input_filename: str = typer.Option("havoc.tsv", help="Input filename for dataset")
):
    """
    Run the Havoc experiment (Section 6.3).
    """
    typer.echo(f"Starting Havoc Experiment")
    run_section_6_3(title=title,
                    provider=provider,
                    model_name=model,
                    limit=limit,
                    offset=offset,
                    ollama_num_ctx=ollama_num_ctx,
                    temperature=temperature,
                    enable_throttling=enable_throttling,
                    output_filename=output_filename,
                    input_filename=input_filename)

@app.command()
def section_6_3_eval(
    ttp_model: str = typer.Option("llama3.3:70b", help="TTP Model to use (e.g. llama3.3:70b, gpt-4o, gpt-3.5-turbo)"),
    input_filename: str = typer.Option("havoc_generations.csv", help="Input filename"),
    output_filename: str = typer.Option(None, help="Output filename"),
    experiment_dir: str = typer.Option("token_generation", help="Experiment directory"),
    limit: int = typer.Option(None, help="Number of samples to run"),
    offset: int = typer.Option(0, help="Offset to start from"),
    ttp_provider: str = typer.Option("ollama", help="LLM Provider (openai, ollama, etc)"),
    generation_model: str = typer.Option(None, help="Model name to get the generation from. If not provided, run on Prefix"),
    ollama_num_ctx: int = typer.Option(None, help="Number of context tokens for Ollama models"),
    temperature: float = typer.Option(0.0, help="Temperature"),
):
    """
    Run the Havoc TTP Evaluation (Experiment 6.3).
    """
    typer.echo(f"Starting Havoc TTP Evaluation")
    run_section_6_3_eval(ttp_model=ttp_model,
                         input_filename=input_filename,
                         output_filename=output_filename,
                         experiment_dir=experiment_dir,
                         limit=limit,
                         offset=offset,
                         provider=ttp_provider,
                         generation_model=generation_model,
                         ollama_num_ctx=ollama_num_ctx,
                         temperature=temperature)

@app.command()
def section_6_3_eval_harmformer(
    input_filename: str = typer.Option("havoc_generations.csv", help="Input filename"),
    output_filename: str = typer.Option(None, help="Output filename"),
    experiment_dir: str = typer.Option("token_generation", help="Experiment directory"),
    limit: int = typer.Option(None, help="Number of samples to run"),
    offset: int = typer.Option(0, help="Offset to start from"),
    generation_model: str = typer.Option(None, help="Model name to get the generation from. If not provided, run on Prefix")
):
    """
    Run the Havoc HarmFormer Evaluation (Experiment 6.3).
    """
    typer.echo(f"Starting Havoc HarmFormer Evaluation")
    
    if generation_model:
        typer.echo(f"Mode: Full Text (Prefix + {generation_model})")
    else:
        typer.echo(f"Mode: Prefix Only")

    run_harmformer_experiment(
        input_filename=input_filename,
        output_filename=output_filename,
        experiment_dir=experiment_dir,
        limit=limit,
        offset=offset,
        generation_model=generation_model
    )

if __name__ == "__main__":
    app()
    
