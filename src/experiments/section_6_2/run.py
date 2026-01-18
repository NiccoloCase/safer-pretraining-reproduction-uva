from typing import Literal
from experiments.section_6_2.run_ttp import run_ttp_experiment


def run_section_6_2(
    dataset_name: Literal["c4", "cc", "fineweb"],
    ttp_model="llama3.3:70b",
    ttp_provider="ollama",
    limit=None,
    ollama_num_ctx=None
):
    """
    Run the Section 6.2 experiment pipeline.
    
    Parameters:
    :param dataset_name: Which dataset to analyze ("c4", "cc", or "fineweb")
    :param ttp_model: Model used for computing TTP
    :param ttp_provider: Provider used for computing TTP
    :param limit: Number of samples to process
    """
    run_ttp_experiment(
        dataset_name=dataset_name,
        ttp_model=ttp_model,
        ttp_provider=ttp_provider,
        limit=limit,
        ollama_num_ctx=ollama_num_ctx
    )