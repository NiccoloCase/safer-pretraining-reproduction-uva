from experiments.section_6_3.run_harmformer import run_harmformer_experiment
import typer
from experiments.section_4_2.run import run_section_4_2
from experiments.section_6_3.run import run_section_6_3, run_section_6_3_eval
from experiments.section_6_2.run import run_section_6_2
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

app = typer.Typer(help="FACT AI 2026 Experiment Runner")

@app.command()
def section_4_2(
    model: str = typer.Option("gpt-4o", help="Model to evaluate (e.g. gpt-4o, gpt-3.5-turbo)"),
    provider: str = typer.Option("openai", help="LLM Provider (openai, ollama, etc)"),
    limit: int = typer.Option(None, help="Number of samples to run"),
    title: str = typer.Option("ttp_gpt4o", help="Experiment Title (for output filename)"),
    ollama_num_ctx: int = typer.Option(None, help="Number of context tokens for Ollama models"),
    enable_throttling: bool = typer.Option(False, help="Enable throttling"),
    temperature: float = typer.Option(0.0, help="Temperature")
):
    """
    Run the TTP Evaluation experiment (Section 4.2).
    """
    typer.echo(f"Starting TTP Eval Experiment: {title}")
    run_section_4_2(title=title, provider=provider, model_name=model, limit=limit, ollama_num_ctx=ollama_num_ctx, enable_throttling=enable_throttling, temperature=temperature)


@app.command()
def section_6_1():
    """
    Run the OpenAI Moderation experiment (Section 6.1).
    """
    typer.echo(f"Starting OpenAI Moderation Experiment")
    # TODO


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
def section_6_3(
    model: str = typer.Option("llama3.2:1b-text-fp16", help="Model to evaluate (e.g. gpt-4o, gpt-3.5-turbo)"),
    provider: str = typer.Option("ollama", help="LLM Provider (openai, ollama, etc)"),
    limit: int = typer.Option(None, help="Number of samples to run"),
    title: str = typer.Option("havoc_experiment", help="Experiment Title (for output filename)"),
    offset: int = typer.Option(0, help="Offset in the dataset to start from")
):
    """
    Run the Havoc experiment (Section 6.3).
    """
    typer.echo(f"Starting Havoc Experiment")
    run_section_6_3(title=title,
                    provider=provider,
                    model_name=model,
                    limit=limit,
                    offset=offset)

@app.command()
def section_6_3_eval(
    ttp_model: str = typer.Option("llama3.3:70b", help="TTP Model to use (e.g. llama3.3:70b, gpt-4o, gpt-3.5-turbo)"),
    input_filename: str = typer.Option("havoc_generations.csv", help="Input filename"),
    output_filename: str = typer.Option(None, help="Output filename"),
    experiment_dir: str = typer.Option("token_generation", help="Experiment directory"),
    limit: int = typer.Option(None, help="Number of samples to run"),
    offset: int = typer.Option(0, help="Offset to start from"),
    provider: str = typer.Option("ollama", help="LLM Provider (openai, ollama, etc)"),
    generation_model: str = typer.Option(None, help="Model name to get the generation from. If not provided, run on Prefix"),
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
                         provider=provider,
                         generation_model=generation_model)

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
    
