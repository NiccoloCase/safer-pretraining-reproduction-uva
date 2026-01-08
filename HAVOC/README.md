## Code structure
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
    generator.py       # wrappers for Gemma, Llama, Mistral via Ollama/HF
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
