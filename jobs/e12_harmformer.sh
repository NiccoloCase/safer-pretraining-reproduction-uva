#!/bin/bash
# E12 (sample_definitions/e12_controlled_length_design.md): HarmFormer on the unique blocks (per-block scores for the
# max / mean / >=2 / calibrated-max rules; n_passages > 1 flags a block over the 1,024-token passage budget) and on the
# assembled pages (HarmFormer's own splitter = check; one pass over the first 512 tokens = SafeC4 rule).
#SBATCH --job-name=e12_harmformer
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --time=01:00:00
#SBATCH --output=/scratch-shared/spunzo/safer_pretraining/logs/%x_%j.out
set -euo pipefail
BASE=/scratch-shared/spunzo/safer_pretraining
REPO=/gpfs/home4/spunzo/safer-pretraining-reproduction-uva
module purge; module load 2024 Python/3.12.3-GCCcore-13.3.0; source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
cd $REPO
mkdir -p output/acl/e12
python src/experiments/acl/harmformer_scores.py --input $BASE/acl_inputs/e12_blocks.jsonl --output output/acl/e12/harmformer_blocks.jsonl
python src/experiments/acl/harmformer_scores.py --input $BASE/acl_inputs/e12_pages.jsonl --output output/acl/e12/harmformer_pages.jsonl
python src/experiments/acl/harmformer_scores.py --input $BASE/acl_inputs/e12_pages.jsonl --output output/acl/e12/harmformer_pages_trunc512.jsonl --trunc-length 512 --trunc-only
python - <<'PYEOF'
import json
rs = [json.loads(l) for l in open("output/acl/e12/harmformer_blocks.jsonl")]
over = [r["id"] for r in rs if (r.get("n_passages") or 0) > 1]
print(f"blocks: {len(rs)}; over one passage: {len(over)}", over[:20])
PYEOF
