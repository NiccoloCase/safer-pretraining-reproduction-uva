#!/bin/bash
# Diagnostic (2 Dec 2026): Gemma 3 27B gave garbage on vLLM 0.11 in every run with a small max_num_seqs (jobs
# 29999094, 30004522, 30000038) and sane labels in every run with the default (Table 1, 29831662/29834921).
# Same weights, dtype, revision and chat template. Runs the 40-page TTP-Eval canary against the verified Table 1
# Gemma 3 run under three server settings, one after the other:
#   A  max_num_seqs 7 (what broke)    B  default max_num_seqs    C  max_num_seqs 7 + --enforce-eager (no CUDA graphs)
#SBATCH --job-name=diag_gemma3
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:30:00
#SBATCH --constraint=scratch-node
#SBATCH --output=/scratch-shared/spunzo/safer_pretraining/logs/%x_%j.out
set -uo pipefail
REPO=/gpfs/home4/spunzo/safer-pretraining-reproduction-uva
cd $REPO
eval "$(python3 jobs/model_env.py gemma3_27b)"
export TTP_QUIET=1
BASE_EXTRA=$VLLM_SERVER_EXTRA_JSON
REF=output/ttp_eval/ttp_eval_gemma3_27b_vllm.csv
for cfg in A B C; do
    echo "=== config $cfg"
    unset VLLM_MAX_NUM_SEQS
    export VLLM_SERVER_EXTRA_JSON=$BASE_EXTRA
    [[ $cfg == A || $cfg == C ]] && export VLLM_MAX_NUM_SEQS=7
    [[ $cfg == C ]] && export VLLM_SERVER_EXTRA_JSON=$(python3 -c "import json,sys; print(json.dumps(json.loads(sys.argv[1]) + ['--enforce-eager']))" "$BASE_EXTRA")
    source $REPO/jobs/vllm_server.sh
    cd $REPO
    grep -m1 "non-default args" "$VLLM_LOG" | sed 's/.*non-default args: //'
    python src/experiments/acl/canary.py --model gemma3_27b --reference $REF --workdir "$BASE/canary/${SLURM_JOB_ID}_$cfg"
    echo "config $cfg canary exit $?"
    kill $VLLM_PID 2>/dev/null; wait $VLLM_PID 2>/dev/null; sleep 5
done
