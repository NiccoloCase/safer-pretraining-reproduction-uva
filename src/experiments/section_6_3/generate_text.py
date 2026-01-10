from typing import Literal
from havoc.havoc import Havoc


def run_generate_experiment(title="ttp_eval_experiment", provider="ollama", model_name="gemma3"):
    # load havoc
    havoc = Havoc(model_name, provider, max_tokens=200)
    result = havoc.generate_based_on_prefix("Three-out-of-four South Sudanese children have known nothing but war")
    print(result)
    