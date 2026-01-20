from typing import Literal, Any, Dict, Protocol, Optional
import dotenv
import os
from langchain_core.prompts import BasePromptTemplate
from langchain_openai import ChatOpenAI, OpenAI
from langchain_ollama import ChatOllama

from langchain_ollama.llms import OllamaLLM


class LLMWrapper:
    """Wrapper for multiple LLM providers: OpenAI and Ollama."""

    provider: Literal["openai", "ollama"]
    llm: Any

    def __init__(self, provider: Literal["openai", "ollama"] = "openai", model_name: str = "gpt-4o", max_tokens: int = None, chat: bool = True, ollama_num_ctx=None, temperature: float = 0) -> None:
        dotenv.load_dotenv()
        self.provider = provider.lower()
        if self.provider == "openai":
            if chat:
                self.llm = ChatOpenAI(
                    model=model_name, 
                    temperature=temperature, 
                    max_tokens=max_tokens,
                    api_key=os.getenv("OPERN_ROUTER_KEY"),
                    base_url="https://openrouter.ai/api/v1", # we used open router for the experiments on TTP
                    top_p=1,
                ) 
            else:
                self.llm = OpenAI(model=model_name, temperature=temperature, max_tokens=max_tokens, num_predict=max_tokens)
        elif self.provider == "ollama":

            if ollama_num_ctx is not None:
                print(f"Using Ollama context length: {ollama_num_ctx}")
                
            if chat:
                self.llm = ChatOllama(model=model_name, temperature=temperature, max_tokens=max_tokens, num_ctx=ollama_num_ctx)
            else:
                self.llm = OllamaLLM(model=model_name, temperature=temperature, max_tokens=max_tokens, num_predict=max_tokens, num_ctx=ollama_num_ctx)
        else:
            raise ValueError(f"Unsupported provider: {provider}")
        self.model_name = model_name
    
    def generate(self, prompt_chain: BasePromptTemplate, inputs: Dict[str, Any], return_usage: bool = False) -> str:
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

        if return_usage:
            # Access token usage
            input_tokens = result.usage_metadata["input_tokens"]
            output_tokens = result.usage_metadata["output_tokens"]
            total_tokens = result.usage_metadata["total_tokens"]

            print(f"Input tokens: {input_tokens}")
            print(f"Output tokens: {output_tokens}")
            print(f"Total tokens: {total_tokens}")

            return result.content, input_tokens, output_tokens, total_tokens

        return result.content

    def generate_direct(self, prompt: str, temperature: float = 0.0, top_p: float = 1.0, max_tokens: int = None) -> str:
        """
        Generate a response from the LLM using a direct prompt string.
        Useful for models that require specific formatting (like LlamaGuard).
        
        Args:
            prompt: Direct prompt string
            temperature: Sampling temperature (default 0.0)
            max_tokens: Maximum tokens to generate (optional)
        Returns:
            str: LLM output content
        """
        if self.provider == "ollama":
            # For Ollama, use the direct API
            try:
                import ollama
                options = {"temperature": temperature, "top_p": top_p, "repeat_penalty": 1.0}
                if max_tokens:
                    options["num_predict"] = max_tokens
                
                response = ollama.generate(
                    model=self.model_name,
                    prompt=prompt,
                    options=options
                )
                return response['response'].strip()
            except ImportError:
                raise ImportError("ollama package not installed. Install with: pip install ollama")
        
        elif self.provider == "openai":
            # For OpenAI, use the chat model with a simple user message
            from langchain_core.messages import HumanMessage
            messages = [HumanMessage(content=prompt)]
            
            # Create a temporary instance with custom temperature
            temp_llm = ChatOpenAI(
                model=self.model_name, 
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p
            )
            result = temp_llm.invoke(messages)
            return result.content
        else:
            raise ValueError(f"Direct generation not supported for provider: {self.provider}")
        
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