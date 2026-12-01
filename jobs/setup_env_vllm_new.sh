#!/bin/bash
# Second venv with a current vLLM, only for models that vLLM 0.11 cannot serve (E5: Shieldstral needs vLLM >= 0.26).
# Every TTP run keeps using $BASE/venv (vLLM 0.11.0). Selected in jobs/vllm_server.sh with VLLM_VENV=$BASE/venv_vllm_new.
# Also prefetches the E5 guard checkpoints into the shared HF cache (pinned revisions).
#SBATCH --job-name=setup_vllm_new
#SBATCH --partition=staging
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --output=/scratch-shared/spunzo/safer_pretraining/logs/%x_%j.out
set -euo pipefail
BASE=/scratch-shared/spunzo/safer_pretraining
REPO=/gpfs/home4/spunzo/safer-pretraining-reproduction-uva
module purge
module load 2024 Python/3.12.3-GCCcore-13.3.0
export PIP_CACHE_DIR=$BASE/pip_cache
python -m venv $BASE/venv_vllm_new
source $BASE/venv_vllm_new/bin/activate
pip install --upgrade pip
pip install "vllm==0.34.0" "mistral-common>=1.11.5" python-dotenv pandas requests
pip freeze > $BASE/venv_vllm_new_freeze.txt
python -c "import vllm, mistral_common, torch; print('vllm', vllm.__version__, 'mistral_common', mistral_common.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda)"

set -a; source $REPO/.env; set +a
export HF_HOME=$BASE/hf_cache
python - <<'PYEOF'
from huggingface_hub import snapshot_download
for repo, rev in [("mistralai/Shieldstral-1.0-3B", "2bee23abfda3100a092272f402910449148a4a64"),
                  ("Qwen/Qwen3Guard-Gen-8B", "4505cb1a6f1864f21f8b27f7daf1b9a1aab6edbb")]:
    p = snapshot_download(repo, revision=rev)
    print("cached", repo, rev, p)
PYEOF
echo "ENV READY"
