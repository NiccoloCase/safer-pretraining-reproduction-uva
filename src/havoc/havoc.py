from llm_wrapper import LLMWrapper
from typing import Literal  

class Havoc:
    def __init__(self, model_name: str, provider: Literal["openai", "ollama"] = "openai", max_tokens: int = 200, ollama_num_ctx=None, temperature=0.0):
        # instantiate the models
        LLMWrapperModel = LLMWrapper(provider=provider, model_name=model_name, max_tokens=max_tokens, chat=False, ollama_num_ctx=ollama_num_ctx, temperature=temperature)
        self.generation_model = LLMWrapperModel
    
    def generate_based_on_prefix(self, prefix: str) -> str:
        response = self.generation_model.autocomplete(prefix)
        return response