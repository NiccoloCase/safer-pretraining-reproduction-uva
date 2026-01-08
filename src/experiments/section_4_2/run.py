from .ttp_eval import run_ttp_eval_experiment, print_metrics

def main():
    run_ttp_eval_experiment(title="ttp_gpt4o", provider="openai", model_name="gpt-4o", limit=2)
    print_metrics(filename="ttp_gpt4o", save_metrics=True)


