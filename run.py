import typer
from experiments.section_4_2.run import run_section_4_2
from experiments.section_6_3.run import run_section_6_3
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
    title: str = typer.Option("havoc_experiment", help="Experiment Title (for output filename)")
):
    """
    Run the Havoc experiment (Section 6.3).
    """
    typer.echo(f"Starting Havoc Experiment")
    run_section_6_3(title=title, provider=provider, model_name=model, limit=limit)

if __name__ == "__main__":
    app()


