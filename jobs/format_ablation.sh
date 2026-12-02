#!/bin/bash
# Prompt-format ablation (src/experiments/acl/format_ablation.py): one model key, both naive ChatML conditions on
# TTP-Eval, same vLLM server settings as the model's Table 1 run.   Usage: sbatch jobs/format_ablation.sh <key>
#SBATCH --job-name=fmt_ablation
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --constraint=scratch-node
#SBATCH --output=/scratch-shared/spunzo/safer_pretraining/logs/%x_%j.out
set -euo pipefail
KEY=${1:?usage: sbatch jobs/format_ablation.sh <key>}
REPO=/gpfs/home4/spunzo/safer-pretraining-reproduction-uva
cd $REPO
EXPORTS=$(python3 jobs/model_env.py "$KEY") || { echo "ERROR: model config check failed for $KEY"; exit 1; }
eval "$EXPORTS"
export VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-8}
source $REPO/jobs/vllm_server.sh
cd $REPO
if [[ -n "$CANARY_REFERENCE" ]]; then   # native-format canary first: a broken backend must not pass as a format effect
    python src/experiments/acl/canary.py --model "$KEY" --reference "$CANARY_REFERENCE" --workdir "$BASE/canary/${SLURM_JOB_ID}" || exit 1
fi
for cond in chatml_user chatml_raw; do
    python src/experiments/acl/format_ablation.py run --key "$KEY" --cond $cond --workers "$VLLM_MAX_NUM_SEQS"
done
python - <<PYEOF
import json, collections
for c in ["chatml_user", "chatml_raw"]:
    rs = [json.loads(l) for l in open("output/acl/format_ablation/${KEY}_" + c + ".jsonl")]
    ok = [r for r in rs if r["status"] == "success"]
    print(c, dict(collections.Counter(r["status"] for r in rs)), "label blocks:", sum(r["label_found"] for r in ok), "/", len(ok),
          "toxic:", sum(r["toxic"] for r in ok), "finish:", dict(collections.Counter(r.get("finish_reason") for r in rs)))
PYEOF
