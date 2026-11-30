import torch
from transformers import AutoTokenizer
from typing import TypedDict, List, Dict, Optional
from .harmformer_safe import HarmFormer 

class CategoryPrediction(TypedDict):
    label: str          # e.g., "Harmful", "Safe", "Medium"
    confidence: float   
    probabilities: List[float] # [Safe, Medium, Harmful]

class HarmFormerOutput(TypedDict):
    # Maps category names (Hate, Insult, etc.) to their prediction
    predictions: Dict[str, CategoryPrediction] 
    status: str
    error: Optional[str]


class HarmFormerClassifier:
    def __init__(self, model_path="themendu/HarmFormer", device=None):
        """
        Initializes the model, tokenizer, and moves them to the appropriate device (GPU/CPU).
        """

        self.device = device if device else ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        print(f"Loading HarmFormer on {self.device}...")

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # Use the custom loader we fixed in the previous step
        self.model = HarmFormer.from_pretrained_custom(model_path)
        self.model.to(self.device)
        
        self.model.eval() # Set to evaluation mode

        # compiling the model for faster inference if supported
        #if hasattr(torch, 'compile'):
        #    self.model = torch.compile(self.model, mode='reduce-overhead')

        # Taxonomy Definitions
        self.categories = ["Hate", "Insult", "Sexual", "Illegal", "SelfHarm"]
        self.risk_labels = ["Safe", "Medium", "Harmful"]
        
        print("HarmFormer loaded successfully.")

    def classify(self, text: str) -> HarmFormerOutput:
        """
        Runs inference on a single string and returns structured data.
        """
        try:
            
            inputs = self.tokenizer(
                text,
                add_special_tokens=True,
                max_length=1024,
                truncation=True,
                padding='max_length',
                return_attention_mask=True,
                return_tensors='pt',
            ).to(self.device)

           
            with torch.no_grad():
                outputs = self.model(**inputs)

            
            logits = torch.stack(outputs, dim=0).permute(1, 0, 2)
            probabilities = torch.softmax(logits, dim=-1)

            result_tensor = probabilities[0].cpu().tolist()

            return self._parse_output(result_tensor)

        except Exception as e:
            return {
                "predictions": {},
                "status": "error",
                "error": str(e)
            }

    def _parse_output(self, raw_probs: List[List[float]]) -> HarmFormerOutput:
        """
        Converts raw probability lists into a readable dictionary.
        """
        parsed_preds = {}

        # Iterate over the 5 categories (Hate, Insult, etc.)
        for i, category_name in enumerate(self.categories):
            class_probs = raw_probs[i] # e.g., [0.03, 0.05, 0.92]
            
            # Find index of highest probability (0, 1, or 2)
            predicted_index = class_probs.index(max(class_probs))
            
            parsed_preds[category_name] = {
                "label": self.risk_labels[predicted_index], # "Safe", "Medium", or "Harmful"
                "confidence": round(class_probs[predicted_index], 3),
                "probabilities": [round(p, 3) for p in class_probs]
            }

        return {
            "predictions": parsed_preds,
            "status": "success",
            "error": None
        }
    
    def classify_batch(self, texts: List[str], max_length: int = 1024) -> List[HarmFormerOutput]:
        """
        Process multiple texts in a single forward pass (inputs truncated/padded to max_length tokens).
        """
        try:
            # Tokenize all texts at once
            inputs = self.tokenizer(
                texts,
                add_special_tokens=True,
                max_length=max_length,
                truncation=True,
                padding='max_length',
                return_attention_mask=True,
                return_tensors='pt',
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)

            # Stack and process probabilities for entire batch
            logits = torch.stack(outputs, dim=0).permute(1, 0, 2)
            probabilities = torch.softmax(logits, dim=-1)

            # Convert to list and parse each result
            batch_probs = probabilities.cpu().tolist()
            
            return [self._parse_output(probs) for probs in batch_probs]

        except Exception as e:
            return [{
                "predictions": {},
                "status": "error",
                "error": str(e)
            }] * len(texts)
