import sys
from pathlib import Path
import argparse


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))


def main():
    parser = argparse.ArgumentParser(
        description="[Re] Towards Safer Pretraining"
    )
    parser.add_argument(
        "command",
        choices=["ttp", "openai-mod", "ttp-eval"],
        help="Task to run"
    )

    args = parser.parse_args()

    if args.command == "ttp": # TODO: remove 
        from TTP.ttp import main as ttp_main
        ttp_main()


    if args.command == "openai-mod":
        from experiments.openai_mod_experiment import run_openai_experiment_ttp
        
        #run_openai_experiment_ttp(title="ttp_gemma3", provider="ollama", model_name="gemma3", limit=3)
        run_openai_experiment_ttp(title="ttp_gpt4o", provider="openai", model_name="gpt-4o", limit=3)
        
    if args.command == "ttp-eval":
        from experiments.ttp_eval_experiment import run_ttp_eval_experiment, print_metrics

        run_ttp_eval_experiment(title="ttp_gpt4o", provider="openai", model_name="gpt-4o", limit=2)
        print_metrics(filename="ttp_gpt4o", save_metrics=True)


if __name__ == "__main__":
    main()
