#!/bin/bash
# CPU: cache HarmFormer (main == pinned commit) + its Longformer base, build the E2c SafeC4 sample.
#SBATCH --job-name=acl_prep_hf
#SBATCH --partition=staging
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=/scratch-shared/spunzo/safer_pretraining/logs/%x_%j.out
set -euo pipefail
BASE=/scratch-shared/spunzo/safer_pretraining
REPO=/gpfs/home4/spunzo/safer-pretraining-reproduction-uva
module purge; module load 2024 Python/3.12.3-GCCcore-13.3.0; source $BASE/venv/bin/activate
set -a; source $REPO/.env; set +a
export HF_HOME=$BASE/hf_cache
cd $REPO
python - <<'PYEOF'
from huggingface_hub import snapshot_download
p = snapshot_download("themendu/HarmFormer", revision="main")
assert p.rstrip("/").endswith("29877c6c166e0099e7dfcea8fd65739e44ead3fb"), f"HarmFormer main moved: {p}"
print("HarmFormer", p)
print("Longformer base", snapshot_download("allenai/longformer-base-4096", revision="main"))
PYEOF
python src/experiments/acl/build_inputs.py safec4 --out $BASE/acl_inputs/e2c_safec4.jsonl
