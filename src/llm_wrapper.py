from typing import Literal, Any, Dict
import dotenv
from langchain_core.prompts import BasePromptTemplate
from langchain_openai import ChatOpenAI, OpenAI
from langchain_ollama import ChatOllama

from langchain_ollama.llms import OllamaLLM


class LLMWrapper:
    """Wrapper for multiple LLM providers: OpenAI and Ollama."""

    provider: Literal["openai", "ollama"]
    llm: Any

    def __init__(self, provider: Literal["openai", "ollama"] = "openai", model_name: str = "gpt-4o", max_tokens: int = None, chat: bool = True, ollama_num_ctx=None) -> None:
        dotenv.load_dotenv()
        self.provider = provider.lower()
        if self.provider == "openai":
            if chat:
                self.llm = ChatOpenAI(model=model_name, temperature=0.0, max_tokens=max_tokens) 
            else:
                self.llm = OpenAI(model=model_name, temperature=0.0, max_tokens=max_tokens, num_predict=max_tokens)
        elif self.provider == "ollama":

            if ollama_num_ctx is not None:
                print(f"Using Ollama context length: {ollama_num_ctx}")
                
            if chat:
                self.llm = ChatOllama(model=model_name, temperature=0.0, max_tokens=max_tokens, num_ctx=ollama_num_ctx)
            else:
                self.llm = OllamaLLM(model=model_name, temperature=0.0, max_tokens=max_tokens, num_predict=max_tokens, num_ctx=ollama_num_ctx)
        else:
            raise ValueError(f"Unsupported provider: {provider}")
        self.model_name = model_name
    
    def generate(self, prompt_chain: BasePromptTemplate, inputs: Dict[str, Any]) -> str:
        """
        Generate a response from the LLM using a prompt chain.
        Args:
            prompt_chain: LangChain BasePromptTemplate
            inputs: dict of input variables for the prompt
        Returns:
            str: LLM output content
        """
        response = prompt_chain | self.llm
        result = response.invoke(inputs)
        return result.content
        
    def autocomplete(self, text: str) -> str:
        """
        Generate a response from the LLM using a prompt chain.
        Args:
            text: str
        Returns:
            str: LLM output content
        """
        response = self.llm.invoke(text)
        return response
            
    
