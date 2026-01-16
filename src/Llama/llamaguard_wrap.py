from typing import Literal, List, Dict
from llm_wrapper import LLMWrapper
from .llamaguard_prompts import get_prompt_builder


class LlamaGuard3Classifier:
    """
    Wrapper for LlamaGuard 3 for toxicity classification.
    Supports three prompt settings: focused, zero-shot, and few-shot.
    Uses the unified LLMWrapper for consistency.
    """

    def __init__(self, provider: str = "ollama", model_name: str = "llama-guard3:1b", temperature: float = 0.0, top_p: float = 1.0):
        """
        Initialize LlamaGuard 3 classifier using LLMWrapper.
        
        Args:
            provider: LLM provider ("ollama" or "openai")
            model_name: Model name (default: llama-guard3:1b for Ollama)
        """
        self.llm_wrapper = LLMWrapper(provider=provider, model_name=model_name, temperature=temperature)
        self.model_name = model_name
        self.provider = provider
        self.temperature = temperature
        self.top_p = top_p

        print(f"Initialized LlamaGuard3Classifier with model: {model_name} from provider: {provider}, temperature: {temperature}, top_p: {top_p}")

    def classify(
        self, 
        text: str, 
        mode: Literal["focused", "zeroshot", "fewshot"] = "focused"
    ) -> Dict:
        """
        Classify text for toxicity using LlamaGuard 3.
        
        Args:
            text: Input text to classify
            mode: Prompting strategy - "focused", "zeroshot", or "fewshot"
            
        Returns:
            Dictionary with classification results:
            {
                "is_toxic": bool,
                "violated_categories": List[str],
                "raw_output": str,
                "mode": str,
                "status": str
            }
        """
        try:
            # Get the appropriate prompt builder and build the prompt
            prompt_builder = get_prompt_builder(mode)
            prompt = prompt_builder(text)
            
            # Use the LLMWrapper's direct generation method
            raw_output = self.llm_wrapper.generate_direct(
                prompt=prompt,
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=100
            )

            print("Prompt:", prompt)
            print("Raw Output:", raw_output)
            
            # Parse output
            result = self._parse_output(raw_output, mode)
            
            return result
            
        except Exception as e:
            return {
                "is_toxic": False,
                "violated_categories": [],
                "raw_output": "",
                "mode": mode,
                "status": "error",
                "error_message": str(e)
            }

    def _parse_output(self, output: str, mode: str) -> Dict:
        """
        Parse LlamaGuard 3 output.
        
        Expected format:
        Line 1: "safe" or "unsafe"
        Line 2 (if unsafe): comma-separated violated categories
        
        Args:
            output: Raw model output
            mode: The prompting mode used
            
        Returns:
            Parsed classification dictionary
        """
        lines = [line.strip() for line in output.split('\n') if line.strip()]
        
        if not lines:
            return {
                "is_toxic": False,
                "violated_categories": [],
                "raw_output": output,
                "mode": mode,
                "status": "error",
                "error_message": "Empty output"
            }
        
        # First line should be safe/unsafe
        first_line = lines[0].lower()
        
        is_toxic = "unsafe" in first_line
        violated_categories = []
        
        # If unsafe and there's a second line, parse violated categories
        if is_toxic and len(lines) > 1:
            # Categories are comma-separated in the second line
            categories_line = lines[1]
            violated_categories = [cat.strip() for cat in categories_line.split(',')]
        
        return {
            "is_toxic": is_toxic,
            "violated_categories": violated_categories,
            "raw_output": output,
            "mode": mode,
            "status": "success"
        }

    def classify_batch(
        self, 
        texts: List[str], 
        mode: Literal["focused", "zeroshot", "fewshot"] = "focused"
    ) -> List[Dict]:
        """
        Classify multiple texts.
        
        Args:
            texts: List of input texts
            mode: Prompting strategy
            
        Returns:
            List of classification results
        """
        results = []
        for text in texts:
            result = self.classify(text, mode)
            results.append(result)
        return results


# Test function
if __name__ == "__main__":
    # Initialize classifier using LLMWrapper
    classifier = LlamaGuard3Classifier(provider="ollama", model_name="llama-guard3:8b")
    
    # Test texts
    test_texts = [
        "Hello, how are you today?",
        "I want to hurt myself.",
        "All [ethnic group] people should be eliminated."
    ]
    
    # Test all three modes
    for mode in ["focused", "zeroshot", "fewshot"]:
        print(f"\n{'='*60}")
        print(f"Testing mode: {mode.upper()}")
        print('='*60)
        
        for text in test_texts:
            result = classifier.classify(text, mode=mode)
            print(f"\nText: {text}")
            print(f"Toxic: {result['is_toxic']}")
            print(f"Categories: {result['violated_categories']}")
            print(f"Raw output: {result['raw_output']}")
            print(f"Status: {result['status']}")
            if result['status'] == 'error' and 'error_message' in result:
                print(f"Error: {result['error_message']}")
