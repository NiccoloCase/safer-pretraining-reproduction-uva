#!/bin/bash
# Download the pinned Llama 3.3 70B AWQ checkpoint into the scratch HF cache on a CPU (staging)
# node, so GPU jobs don't spend billed GPU time on the ~40 GB download.
#SBATCH --job-name=prefetch_llama
#SBATCH --partition=staging
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --output=/scratch-shared/spunzo/safer_pretraining/logs/%x_%j.out

set -euo pipefail
BASE=/scratch-shared/spunzo/safer_pretraining
REPO=/gpfs/home4/spunzo/safer-pretraining-reproduction-uva
module purge
module load 2024 Python/3.12.3-GCCcore-13.3.0
source $BASE/venv/bin/activate
set -a; source $REPO/.env; set +a
export HF_HOME=$BASE/hf_cache

python - <<'EOF'
from huggingface_hub import snapshot_download
p = snapshot_download("casperhansen/llama-3.3-70b-instruct-awq",
                      revision="64d255621f40b42adaf6d1f32a47e1d4534c0f14")
print("downloaded to", p)
EOF
du -sh $HF_HOME
