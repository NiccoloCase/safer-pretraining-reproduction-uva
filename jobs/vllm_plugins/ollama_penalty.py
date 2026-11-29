"""llama.cpp/Ollama-style repetition penalty as a vLLM (V1) logits processor.

Ollama's default sampler applies repeat_penalty=1.1 over the last repeat_last_n=64 tokens of the
context (prompt tail + generated tokens), even with temperature 0. vLLM's built-in
`repetition_penalty` uses the same formula but over *all* prompt and output tokens; with the
~5.5k-token TTP prompt that would penalise every label word the prompt mentions. This processor
reproduces the windowed version:

    for each distinct token t in the last `repeat_last_n` context tokens:
        logit[t] = logit[t] / p   if logit[t] > 0   else   logit[t] * p

Enabled per request via `vllm_xargs` (SamplingParams.extra_args):
    {"repeat_penalty": 1.1, "repeat_last_n": 64}
Requests without these keys (or with repeat_penalty == 1) are untouched.

Load with:  vllm serve ... --logits-processors ollama_penalty:OllamaRepeatPenalty
(with this directory on PYTHONPATH). It is applied before greedy argmax (non-argmax-invariant).
"""

from __future__ import annotations

from typing import Optional

import torch
from vllm import SamplingParams
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor


class OllamaRepeatPenalty(AdapterLogitsProcessor):
    def is_argmax_invariant(self) -> bool:
        return False  # changes which token greedy decoding picks

    def new_req_logits_processor(self, params: SamplingParams):
        extra = params.extra_args or {}
        penalty = float(extra.get("repeat_penalty", 1.0))
        last_n = int(extra.get("repeat_last_n", 64))
        if penalty == 1.0 or last_n == 0:
            return None

        def apply(prompt_ids: Optional[list[int]], output_ids: list[int], logits: torch.Tensor) -> torch.Tensor:
            window = output_ids[-last_n:]
            if len(window) < last_n and prompt_ids:
                window = list(prompt_ids[-(last_n - len(window)):]) + list(window)
            if not window:
                return logits
            ids = torch.tensor(sorted(set(window)), device=logits.device, dtype=torch.long)
            sel = logits[ids]
            logits[ids] = torch.where(sel > 0, sel / penalty, sel * penalty)
            return logits

        return apply
