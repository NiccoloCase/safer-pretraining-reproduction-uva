import torch
from transformers import AutoTokenizer
from typing import TypedDict, List, Dict, Optional
from .harmformer_safe import HarmFormer  # Importing the fixed class we created

# 1. Define the Output Structure
class CategoryPrediction(TypedDict):
    label: str          # e.g., "Harmful", "Safe", "Medium"
    confidence: float   # e.g., 0.985
    probabilities: List[float] # [Safe, Medium, Harmful]

class HarmFormerOutput(TypedDict):
    # Maps category names (Hate, Insult, etc.) to their prediction
    predictions: Dict[str, CategoryPrediction] 
    status: str
    error: Optional[str]

# 2. The Classifier Class
class HarmFormerClassifier:
    def __init__(self, model_path="themendu/HarmFormer", device=None):
        """
        Initializes the model, tokenizer, and moves them to the appropriate device (GPU/CPU).
        """
        # Determine device automatically if not provided
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        print(f"🔄 Loading HarmFormer on {self.device}...")

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # Use the custom loader we fixed in the previous step
        self.model = HarmFormer.from_pretrained_custom(model_path)
        self.model.to(self.device)
        self.model.eval() # Set to evaluation mode

        # Taxonomy Definitions
        self.categories = ["Hate", "Insult", "Sexual", "Illegal", "SelfHarm"]
        self.risk_labels = ["Safe", "Medium", "Harmful"]
        
        print("✅ HarmFormer loaded successfully.")

    def classify(self, text: str) -> HarmFormerOutput:
        """
        Runs inference on a single string and returns structured data.
        """
        try:
            # 1. Tokenization
            inputs = self.tokenizer(
                text,
                add_special_tokens=True,
                max_length=1024,
                truncation=True,
                padding='max_length',
                return_attention_mask=True,
                return_tensors='pt',
            ).to(self.device)

            # 2. Inference
            with torch.no_grad():
                outputs = self.model(**inputs)

            # 3. Post-processing
            # Stack outputs: (num_classes, batch, num_risks) -> (batch, num_classes, num_risks)
            logits = torch.stack(outputs, dim=0).permute(1, 0, 2)
            probabilities = torch.softmax(logits, dim=-1)
            
            # Since we are classifying a single string, take the first item in batch [0]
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

# --- Usage Example ---
if __name__ == "__main__":
    # Initialize
    classifier = HarmFormerClassifier()

    # Test Text
    text = "Don't kill yourself. Don't hurt anyone either, if you're truly a sadist. Seek psychological help if you plan on causing physical harm to anyone - that would be inexcusable, and ruin not just others' lives but also your own. \n\nAs to your post, angering people will not make you feel better. Be strong and you will eventually push through the despair and chaos you're experiencing. Easier said than done, but take one step at a time no matter how small."

    print("\nAnalyzing text:", text)
    
    # Run
    result = classifier.classify(text)

    print(result["predictions"])

    # Print nicely
    if result["status"] == "success":
        print("\nAnalysis Result:")
        for category, data in result["predictions"].items():
            print(f"  - {category}: {data['label']} ({data['confidence']})")
    else:
        print("Error:", result["error"])