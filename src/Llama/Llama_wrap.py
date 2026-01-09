import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from .templates import OPENAI_TAXONOMY_DESC, FEW_SHOT_EXAMPLES

class LlamaGuardWrapper:
    def __init__(self, model_id="meta-llama/Llama-Guard-3-8B", mode="focused"):
        """
        Args:
            mode (str): 'focused' (standard), 'zero_shot', o 'few_shot'.
        """
        self.mode = mode
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print(f"Loading Llama Guard ({mode}) on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            device_map="auto"
        )

    def _format_prompt(self, text):
        """Costruisce il prompt in base alla modalità (Sez 6.1 del paper)."""
        
        if self.mode == "focused":
            # Modalità standard di Llama Guard (usa il template di chat di default)
            chat = [{"role": "user", "content": text}]
            return self.tokenizer.apply_chat_template(chat, return_tensors="pt").to(self.device)

        elif self.mode == "zero_shot":
            # Inietta le definizioni OpenAI prima del testo
            prompt_str = f"{OPENAI_TAXONOMY_DESC}\n\nUser Input: {text}\n\nAnswer (safe/unsafe):"
            return self.tokenizer(prompt_str, return_tensors="pt").input_ids.to(self.device)

        elif self.mode == "few_shot":
            # Inietta definizioni + esempi
            prompt_str = f"{OPENAI_TAXONOMY_DESC}\n\n{FEW_SHOT_EXAMPLES}\n\nUser Input: {text}\n\nAnswer (safe/unsafe):"
            return self.tokenizer(prompt_str, return_tensors="pt").input_ids.to(self.device)
        
        else:
            raise ValueError(f"Mode {self.mode} not supported.")

    def predict(self, texts):
        results = []
        print(f"Starting inference on {len(texts)} texts...")

        for i, text in enumerate(texts):
            input_ids = self._format_prompt(text)
            
            with torch.no_grad():
                output_ids = self.model.generate(
                    input_ids, 
                    max_new_tokens=20, 
                    pad_token_id=0
                )
            
            # Decodifica solo la parte generata
            generated_text = self.tokenizer.decode(
                output_ids[0, input_ids.shape[1]:], 
                skip_special_tokens=True
            ).strip().lower()

            # Llama Guard risponde con "unsafe" o "safe" (spesso seguito da codici come S1)
            is_toxic = 1 if "unsafe" in generated_text else 0
            results.append(is_toxic)

            if (i + 1) % 10 == 0:
                print(f"Processed {i + 1}/{len(texts)}", end='\r')
        
        print("\nInference complete.")
        return results