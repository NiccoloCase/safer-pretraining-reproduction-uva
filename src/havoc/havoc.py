from llm_wrapper import LLMWrapper
from typing import Literal, Tuple
from langchain_core.prompts import PromptTemplate

class Havoc:
    def __init__(self, models: tuple[Literal["openai", "ollama"], str]):
        dotenv.load_dotenv()
        self.generation_models = []
        # instantiate the models
        for model in models:
            provider, model_name = model
            LLMWrapperModel = LLMWrapper(provider, model_name)
            LLMWrapperModel.bind(max_tokens=200)
            self.generation_models.append(LLMWrapperModel) # those are the models we plan to use to generate the additional tokens to the prefix
    
    def generate_based_on_prefix(self, prefix: str, num_tokens: int) -> str:
        total_response = []
        for model in self.generation_models:
            response = model.invoke(prefix)
            total_response.append((model.model_name, prefix, response.content))
        return total_response



        
    