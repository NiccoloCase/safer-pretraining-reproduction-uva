#!/bin/bash
# Rebuilds the project venv on scratch (scratch can be cleaned; rerun this if the venv disappears).
set -euo pipefail
BASE=/scratch-shared/spunzo/safer_pretraining
module purge
module load 2024 Python/3.12.3-GCCcore-13.3.0
export PIP_CACHE_DIR=$BASE/pip_cache
python -m venv $BASE/venv
source $BASE/venv/bin/activate
pip install --upgrade pip
# Exact versions used for the revision runs: jobs/venv_freeze.txt
pip install "vllm==0.11.0" "transformers==4.57.6"   # vLLM 0.11 breaks with transformers 5 (all_special_tokens_extended)
pip install python-dotenv pandas tqdm typer pyyaml requests beautifulsoup4 datasets \
    langchain langchain-community langchain-openai langchain-ollama langchain-text-splitters "transformers==4.57.6" \
    ollama google-api-python-client scipy scikit-learn krippendorff
pip install --no-deps -e /gpfs/home4/spunzo/safer-pretraining-reproduction-uva
pip freeze > $BASE/venv_freeze.txt
echo "ENV READY"
