"""Print `export` lines for one model key of jobs/table1_models.json (vLLM server + client settings).

Refuses (exit 1) when the prompt audit is missing, was made for another checkpoint revision, or shows
that the chat template drops the system message. Used by jobs/vllm_task.sh:
    EXPORTS=$(python3 jobs/model_env.py <key>) || exit 1; eval "$EXPORTS"
"""

import json
import shlex
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
key = sys.argv[1]
cfg = json.loads((REPO / "jobs" / "table1_models.json").read_text())["models"][key]
audit = json.loads((REPO / "output/ttp_eval/table1_vllm/prompts/summary.json").read_text()).get(key)
if not audit or "needs_merge" not in audit:
    sys.exit(f"no prompt audit for {key}")
if audit.get("revision") != cfg["revision"]:
    sys.exit(f"{key}: prompt audit is for revision {audit.get('revision')}, config has {cfg['revision']}")
if not audit["needs_merge"] and not audit.get("system_text_kept"):
    sys.exit(f"{key}: chat template drops the system message")

server = []
if cfg.get("reasoning_parser"):
    server += ["--reasoning-parser", cfg["reasoning_parser"]]
if cfg.get("dtype"):
    server += ["--dtype", cfg["dtype"]]
server += cfg.get("server_args", [])
env = {
    "VLLM_HF_REPO": cfg["repo"], "VLLM_HF_REVISION": cfg["revision"], "VLLM_MODEL": key,
    "VLLM_MAX_MODEL_LEN": str(cfg["max_model_len"]), "VLLM_TP": str(cfg["gpus"]),
    "VLLM_SERVER_EXTRA_JSON": json.dumps(server), "VLLM_EXTRA_BODY": json.dumps(cfg.get("extra_body", {})),
    "TTP_MERGE_SYSTEM": "1" if audit["needs_merge"] else "0",
    "TEMPERATURE": str(cfg.get("temperature", 0.0)),
    "CANARY_REFERENCE": cfg.get("canary_reference", ""),
    "VLLM_OLLAMA_PARITY": "0",
}
env.update(cfg.get("env", {}))
for k, v in env.items():
    print(f"export {k}={shlex.quote(v)}")
