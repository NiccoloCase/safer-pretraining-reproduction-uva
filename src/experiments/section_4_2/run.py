from experiments.section_4_2.ttp_eval import run_ttp_eval_experiment, print_metrics

def run_section_4_2(title: str = "ttp_gpt4o", provider: str = "openai", model_name: str = "gpt-4o", limit: int = 2, ollama_num_ctx=None, enable_throttling=False, temperature: float = 0.0, workers: int = 1):
    run_ttp_eval_experiment(title=title, provider=provider, model_name=model_name, limit=limit, ollama_num_ctx=ollama_num_ctx, enable_throttling=enable_throttling, temperature=temperature, workers=workers)
    print_metrics(filename=title, save_metrics=True)
