from typing import Literal, Any, Dict, Protocol
import dotenv
from langchain_core.prompts import BasePromptTemplate
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama


class LLMProtocol(Protocol):
    """Protocol for LLMs to enforce the generate interface."""
    def generate(self, prompt_chain: BasePromptTemplate, inputs: Dict[str, Any]) -> str:
        ...


class LLMWrapper:
    """Wrapper for multiple LLM providers: OpenAI and Ollama."""

    provider: Literal["openai", "ollama"]
    llm: Any

    def __init__(self, provider: Literal["openai", "ollama"] = "openai", model_name: str = "gpt-4o") -> None:
        dotenv.load_dotenv()
        self.provider = provider.lower()

        if self.provider == "openai":
            self.llm = ChatOpenAI(model=model_name, temperature=0.0)
        elif self.provider == "ollama":
            if ChatOllama is None:
                raise ImportError("Ollama wrapper not found. Install `langchain` with Ollama support or the `ollama` package.")
            self.llm = ChatOllama(model=model_name, temperature=0.0)
        else:
            raise ValueError(f"Unsupported provider: {provider}")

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
