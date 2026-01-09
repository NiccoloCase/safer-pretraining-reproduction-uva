from experiments.section_4_2.ttp_eval import run_ttp_eval_experiment, print_metrics

def run_section_4_2(title: str = "ttp_gpt4o", provider: str = "openai", model_name: str = "gpt-4o", limit: int = 2):
    run_ttp_eval_experiment(title=title, provider=provider, model_name=model_name, limit=limit)
    print_metrics(filename=title, save_metrics=True)
