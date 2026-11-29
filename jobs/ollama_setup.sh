#!/bin/bash
# Install Ollama and pull the exact Table 1 model on a CPU (staging) node.
#   Version: v0.13.5 (2025-12-18), the last release out for a while before the original
#   Llama TTP-Eval run (output dated 2026-01-11; other Ollama runs 9-12 Jan). The version
#   actually used is unknown; this is an assumption, recorded in results_ledger.md.
#   Model:   llama3.3:70b-instruct-q4_K_M (paper Table 7). Digest recorded in ollama_models.txt.
#SBATCH --job-name=ollama_setup
#SBATCH --partition=staging
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --output=/scratch-shared/spunzo/safer_pretraining/logs/%x_%j.out

set -euo pipefail
OLLAMA_VERSION=${OLLAMA_VERSION:-v0.13.5}
MODEL=llama3.3:70b-instruct-q4_K_M
BASE=/scratch-shared/spunzo/safer_pretraining
DEST=$BASE/ollama/$OLLAMA_VERSION
export OLLAMA_MODELS=$BASE/ollama/models
export OLLAMA_HOST=127.0.0.1:$((20000 + SLURM_JOB_ID % 10000))
mkdir -p "$DEST" "$OLLAMA_MODELS"

if [[ ! -x $DEST/bin/ollama ]]; then
    # Downloaded archive goes into its own empty directory before extraction.
    curl -fL --retry 5 -o "$DEST/ollama-linux-amd64.tgz" \
        "https://github.com/ollama/ollama/releases/download/$OLLAMA_VERSION/ollama-linux-amd64.tgz"
    sha256sum "$DEST/ollama-linux-amd64.tgz" | tee "$DEST/ollama-linux-amd64.tgz.sha256"
    tar -xzf "$DEST/ollama-linux-amd64.tgz" -C "$DEST"
    rm "$DEST/ollama-linux-amd64.tgz"
fi
"$DEST/bin/ollama" --version || true

"$DEST/bin/ollama" serve > "$BASE/logs/ollama_setup_server_$SLURM_JOB_ID.log" 2>&1 &
SERVER=$!; trap 'kill $SERVER 2>/dev/null' EXIT
for i in $(seq 1 60); do "$DEST/bin/ollama" list >/dev/null 2>&1 && break; sleep 2; done

"$DEST/bin/ollama" pull "$MODEL"
{
    echo "ollama $("$DEST/bin/ollama" --version 2>&1 | tail -1)"
    "$DEST/bin/ollama" list
    "$DEST/bin/ollama" show "$MODEL" --modelfile | sed -n '1,200p'   # sed reads to EOF: no SIGPIPE under pipefail
} | tee "$BASE/ollama/ollama_models.txt"
du -sh "$OLLAMA_MODELS"
