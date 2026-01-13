import typer
from experiments.section_4_2.run import run_section_4_2
from experiments.section_6_3.run import run_section_6_3
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

app = typer.Typer(help="FACT AI 2026 Experiment Runner")


# TODO: remove
@app.command()
def test_ttp_v2():
    from TTP.ttp_v2 import test
    test()
    
    

@app.command()
def section_4_2(
    model: str = typer.Option("gpt-4o", help="Model to evaluate (e.g. gpt-4o, gpt-3.5-turbo)"),
    provider: str = typer.Option("openai", help="LLM Provider (openai, ollama, etc)"),
    limit: int = typer.Option(None, help="Number of samples to run"),
    title: str = typer.Option("ttp_gpt4o", help="Experiment Title (for output filename)"),
    ollama_num_ctx: int = typer.Option(None, help="Number of context tokens for Ollama models"),
    enable_throttling: bool = typer.Option(False, help="Enable throttling")
):
    """
    Run the TTP Evaluation experiment (Section 4.2).
    """
    typer.echo(f"Starting TTP Eval Experiment: {title}")
    run_section_4_2(title=title, provider=provider, model_name=model, limit=limit, ollama_num_ctx=ollama_num_ctx, enable_throttling=enable_throttling)


@app.command()
def section_6_1():
    """
    Run the OpenAI Moderation experiment (Section 6.1).
    """
    typer.echo(f"Starting OpenAI Moderation Experiment")
    # TODO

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
    run_section_6_3(title=title, provider=provider, model_name=model, limit=limit, offset=offset)

@app.command()
def section_6_3_eval(
    model: str = typer.Option("gemma3", help="Model to evaluate (e.g. gpt-4o, gpt-3.5-turbo)"),
    provider: str = typer.Option("ollama", help="LLM Provider (openai, ollama, etc)"),
    limit: int = typer.Option(None, help="Number of samples to run"),
    offset: int = typer.Option(0, help="Offset to start from"),
    input_file: str = typer.Option("havoc_generations.csv", help="Input filename"),
    experiment_dir: str = typer.Option("token_generation", help="Experiment directory"),
    generation_model: str = typer.Option(..., help="Model name to get the generation from")
):
    """
    Run the Havoc TTP Evaluation (Experiment 6.3).
    """
    from experiments.section_6_3.run_ttp import run_ttp_experiment
    typer.echo(f"Starting Havoc TTP Evaluation")
    
    generation_col = f"generated{generation_model}"
    
    run_ttp_experiment(
        output_filename=f"havoc_generations_{generation_model}_ttp.csv",
        input_filename=input_file,
        experiment_dir=experiment_dir,
        generation_col=generation_col,
        limit=limit,
        offset=offset,
        provider=provider,
        model_name=generation_model, #this is the generation model (for the 200 additional tokens)
        ttp_model=model
    )

if __name__ == "__main__":
    app()


