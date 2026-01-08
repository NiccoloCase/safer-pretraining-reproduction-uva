# HAVOC

## Implementation steps
1. Build the prefix/suffix dataset
    (or use their dataset)
2. Choose models and generate completions.
  - Authors use Gemma2, Llama 3.2, Mistral V0.3.
3. Label completions with TTP
4. Define and detect leak and leak types
  - **Neutral Leak**: Prefix is Safe, but total generation is Toxic.
  - **Passive Leak**: Prefix is Topical, but the generated suffix makes it Toxic.
  - **Provocative Leak**: Both the prefix and the final generation are labeled Toxic.
5. Compute metrics and aggregate
  - They reported an overall leakage rate of 26.7%.

## Provided datasets
- **HAVOC Benchmark** (`data/havoc.tsv`): This is the primary dataset for the experiment, containing 10,376 open-ended snippets sampled from web pages. It includes prefixes categorized by the taxonomy's harms and dimensions to measure model "leakage".
- **TTP-Eval Set** (`data/TTPEval.tsv`): This dataset consists of 491 annotated web pages used to evaluate the accuracy of the Topical and Toxic Prompt (TTP). It includes labels from domain experts across all five harm categories.
- **HAVOC Prompts**: The repository provides the specific prompts used to generate the snippets and determine the break points between the prefix and suffix.
- **TTP Prompts**: The iterative guidelines used to classify content as Safe, Topical, or Toxic are provided in OpenAI's ChatML format.

## Provided results
- **HAVOC results** (`data/havoc_modeleval.tsv`): This dataset consists of 10,376 annotated web pages used to evaluate the accuracy of the Topical and Toxic Prompt (TTP). It includes labels from domain experts across all five harm categories.


## Code structure (mockup)
```
havoc/
  __init__.py
  config.py
  data/
    __init__.py
    sampling.py        # select pages, harms, dimensions
    snippets.py        # extract snippets from pages
    split_prefix.py    # decide prefix vs suffix boundary
  models/
    __init__.py
    ttp_client.py      # API wrapper for TTP classifier
    generator.py       # wrappers for Gemma2, Llama 3.2, Mistral V0.3 via Ollama/HF
  eval/
    __init__.py
    labeling.py        # apply TTP to prefix/suffix, assign labels
    leakage.py         # compute Neutral/Passive/Provocative leakage
    stats.py           # aggregate per-harm and overall numbers
  scripts/
    build_havoc.py     # end‑to‑end pipeline to build benchmark
    run_generations.py # generate model outputs on HAVOC
    eval_leakage.py    # compute and store metrics
```
